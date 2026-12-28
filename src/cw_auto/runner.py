from __future__ import annotations

from collections import deque
import json
import logging
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from cw_auto.actions import GameActionController
from cw_auto.ai_fallback import AIActionDecision, AIFallbackAdvisor
from cw_auto.config_loader import ConfigBundle
from cw_auto.models import GameSnapshot, RunStats, ScreenState, TeamConfig
from cw_auto.ocr_engine import OcrEngine
from cw_auto.rule_engine import ScreenRule, ScreenRuleEngine
from cw_auto.portrait_bank import (
    OfficialRecCache,
    PortraitBank,
    compute_patch_signature,
    extract_equip_icon_patch,
    extract_official_recommend_icons,
    extract_slot_portrait,
    match_equip_against_official_recs,
)
from cw_auto.strategy import StrategyEngine
from cw_auto.strategy_square import canonicalize_unit_name
from cw_auto.vision import VisionAnalyzer
from cw_auto.win32_client import GlobalSafetyMonitor, Win32GameClient

logger = logging.getLogger(__name__)


class CurrencyWarsRunner:
    """Main finite-state-machine runner for automated Currency Wars (S2 入画奇航)."""

    def __init__(
        self,
        bundle: ConfigBundle,
        team: Optional[TeamConfig] = None,
        client: Optional[Win32GameClient] = None,
        vision: Optional[VisionAnalyzer] = None,
        actions: Optional[GameActionController] = None,
        safety: Optional[GlobalSafetyMonitor] = None,
        on_snapshot: Optional[Callable[[GameSnapshot, RunStats, str], None]] = None,
    ) -> None:
        self.bundle = bundle
        self.settings = bundle.settings
        self.team = team or bundle.get_team()
        self.safety = safety or GlobalSafetyMonitor(self.settings.safety)
        self.client = client or Win32GameClient(
            window_cfg=self.settings.window,
            dry_run=self.settings.runtime.dry_run,
            delay_range=(
                self.settings.runtime.action_delay_min_sec,
                self.settings.runtime.action_delay_max_sec,
            ),
            safety=self.safety,
        )
        self.ocr = OcrEngine()
        self.portrait_bank = PortraitBank(store_dir=bundle.root / "data" / "portraits")
        self.vision = vision or VisionAnalyzer(
            self.ocr,
            bundle.layout,
            self.team,
            bundle.recipes,
            portrait_bank=self.portrait_bank,
        )
        self.strategy = StrategyEngine(self.settings, self.team, bundle.recipes)
        self.actions = actions or GameActionController(self.client, bundle.layout)
        self.rule_engine = ScreenRuleEngine(bundle.root / "config" / "screen_rules.json")
        self.ai_advisor = AIFallbackAdvisor(
            self.settings.ai_fallback, bundle.root, rule_engine=self.rule_engine
        )
        self.on_snapshot = on_snapshot

        self.stats = RunStats()
        self._last_state: ScreenState = ScreenState.UNKNOWN
        self._last_state_change_ts: float = time.monotonic()
        self._last_node_key: str = ""
        self._last_plane: int = 0
        self._last_level: Optional[int] = None
        self._last_gold: Optional[int] = None
        self._level_capped_this_run: bool = False
        self._last_levelup_check: Optional[tuple[Optional[int], Optional[int], int]] = None
        self._low_hp_streak: int = 0
        self._refreshes_this_node: int = 0
        self._shop_checked_this_node: bool = False
        self._shop_close_count_this_node: int = 0
        self._open_shop_attempts_this_node: int = 0
        self._start_battle_attempts_this_node: int = 0
        self._orb_clicks_this_node: int = 0
        self._last_orb_click: Optional[tuple[int, int, int]] = None
        self._ignored_orb_pts: list[tuple[int, int]] = []
        self._equip_attempts_this_node: int = 0
        self._bag_synth_names: dict[int, str] = {}
        self._bag_synth_cursor: Optional[int] = None
        self._bag_synth_done_this_node: bool = False
        self._bag_synth_attempts_this_node: int = 0
        self._failed_synth_pairs: set[tuple[int, int, str]] = set()
        self._consumable_checked_this_node: set[int] = set()
        self._consumable_inspect_cursor: Optional[int] = None
        self._ignored_consumable_sigs: dict[int, np.ndarray] = {}
        self._supply_box_clicks_this_node: int = 0
        self._bought_units_this_run: int = 0
        self._swapped_starters_this_node: int = 0
        self._carry_slot0_aligned_this_node: bool = False
        self._sells_this_node: int = 0
        self._halo_step_attempts: int = 0
        self._halo_refreshes_this_modal: int = 0
        self._supply_scan_texts: dict[int, str] = {}
        self._supply_scan_cursor: Optional[int] = None
        self._prev_bench_slots: set[int] = set()
        self._core_bench_slots: set[int] = set()
        self._starter_board_slots: list[int] = [3, 2, 1]
        self._just_bought_unit: bool = False
        self._pending_buy_unit_name: Optional[str] = None
        self._pending_learn_slot: Optional[tuple[int, str]] = None
        self._last_frame: Optional[np.ndarray] = None
        self._prev_motion_thumb: Optional[np.ndarray] = None
        self._settle_waits: int = 0
        self._last_buy_attempt: Optional[tuple[int, str]] = None
        self._skipped_shop_slots: set[int] = set()
        self._last_deploy_attempt: Optional[tuple[int, int]] = None
        self._failed_deploy_bench: set[int] = set()
        self._tried_swap_bench: set[int] = set()
        self._locked_board_slots: set[tuple[bool, int]] = set()
        self._unsellable_bench_slots: set[int] = set()
        self._last_sell_check: Optional[tuple[int, Optional[np.ndarray]]] = None
        self._refresh_locked_this_node: bool = False
        self._last_refresh_shop_sig: Optional[tuple[str, ...]] = None
        self._refresh_unchanged_streak: int = 0
        self._recent_actions: deque[str] = deque(maxlen=16)
        self._recent_action_keys: deque[tuple[str, tuple]] = deque(maxlen=18)
        self._stall_prev_thumb: Optional[np.ndarray] = None
        self._stall_prev_progress: Optional[tuple] = None
        self._stall_static_ticks: int = 0
        self._ai_calls_this_stall: int = 0
        self._last_wrench_check: Optional[tuple[bool, int, int]] = None
        self._last_swap_check: Optional[tuple[bool, int, Optional[np.ndarray]]] = None
        self._wrenched_this_node: set[tuple[bool, int]] = set()
        self._wrenched_sw_items_this_run: set[str] = set()
        self._last_equip_sig: Optional[np.ndarray] = None
        self._last_equip_target: Optional[tuple[bool, int]] = None
        self._inspected_equip_sig: Optional[np.ndarray] = None
        self._equip_slot_inspected: bool = False
        self._inspected_equip_name: Optional[str] = None
        self._inspected_equip_locked: bool = False
        self._official_rec_cache = OfficialRecCache(self.bundle.root / "logs" / "run_cache" / "official_recs")
        self._rec_query_target: Optional[tuple[bool, int, Optional[str]]] = None
        self._rec_query_patch: Optional[np.ndarray] = None
        self._rec_query_attempts: int = 0
        self._rejected_equip_targets: set[tuple[bool, int]] = set()
        self._skipped_equip_slots: set[int] = set()
        self._equip_slot_cursor: int = 0
        self._equip_target_cursor: int = 0
        self._last_board_front_names: dict[int, str] = {}
        self._last_board_front_costs: dict[int, int] = {}
        self._confirmed_front_names: dict[int, str] = {}
        self._confirmed_back_names: dict[int, str] = {}
        self._confirmed_bench_names: dict[int, str] = {}
        self._choice_wait_count: int = 0
        self._bond_action_clicks: int = 0
        self._auto_battle_sent_for_node: bool = False
        self._battle_auto_confirmed_session: bool = False
        self._battle_no_auto_streak: int = 0
        self._settlement_recorded_for_run: bool = False
        self._frame_counter: int = 0
        self._last_debug_dump_ts: float = 0.0
        self._force_dump_next_frame: bool = False

    def _save_debug_bundle(self, frame, snap: GameSnapshot) -> None:
        debug_dir = self.bundle.root / "logs" / "debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        stem = f"frame_{self._frame_counter:05d}_{snap.state.value}"
        cv2.imwrite(str(debug_dir / f"{stem}_raw.png"), frame)
        self.vision.render_debug_overlay(frame, snap, save_path=debug_dir / f"{stem}.png")
        meta = {
            "state": snap.state.value,
            "stage": snap.stage_text,
            "hp": snap.hp,
            "gold": snap.gold,
            "level": snap.level,
            "pop": [snap.pop_current, snap.pop_max],
            "buttons": snap.action_buttons,
            "shop": [
                {
                    "idx": s.index,
                    "raw": s.raw_text,
                    "unit": s.matched_unit,
                    "cost": s.cost,
                    "hl": s.is_highlighted,
                }
                for s in snap.shop_slots
            ],
            "choices": [
                {"idx": c.index, "title": c.title, "full": c.full_text, "new": c.is_uncollected}
                for c in snap.choice_cards
            ],
            "texts": [
                {
                    "text": d.text,
                    "conf": round(d.confidence, 2),
                    "px": list(d.bbox_px),
                    "norm": [
                        round(d.bbox_px[0] / max(1, snap.frame_width), 3),
                        round(d.bbox_px[1] / max(1, snap.frame_height), 3),
                        round(d.bbox_px[2] / max(1, snap.frame_width), 3),
                        round(d.bbox_px[3] / max(1, snap.frame_height), 3),
                    ],
                }
                for d in snap.raw_texts
            ],
        }
        (debug_dir / f"{stem}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._last_debug_dump_ts = time.monotonic()

    def switch_team(self, team_id: str) -> None:
        self.team = self.bundle.get_team(team_id)
        self.vision = VisionAnalyzer(
            self.ocr,
            self.bundle.layout,
            self.team,
            self.bundle.recipes,
            portrait_bank=self.portrait_bank,
        )
        self.strategy = StrategyEngine(self.settings, self.team, self.bundle.recipes)
        logger.info("已切换托管队伍 -> %s (%s)", self.team.name, self.team.id)

    def stop(self) -> None:
        self.safety.stop_event.set()

    def step_once(self) -> Tuple_StepResult:
        """Capture one frame, classify state, and execute one atomic FSM step."""
        frame, _rect = self.client.capture_frame()
        self._last_frame = frame
        snap = self.vision.analyze(frame)
        self._frame_counter += 1

        now = time.monotonic()
        should_dump = self.settings.runtime.save_debug_frames and (
            self._force_dump_next_frame
            or snap.state != self._last_state
            or (snap.state == ScreenState.UNKNOWN and now - self._last_debug_dump_ts >= 6.0)
            or (snap.state == ScreenState.PREP_PHASE and now - self._last_debug_dump_ts >= 10.0)
        )
        if should_dump:
            self._force_dump_next_frame = False
            self._save_debug_bundle(frame, snap)

        # Verify outcome of any previous AI recovery action OR AI-learned rule (auto-hot-reloads / auto-disables!)
        verify_msg = self.ai_advisor.verify_pending_outcome(frame, snap)
        if verify_msg:
            logger.info("[%s | %s] %s", snap.state.value, snap.stage_text or "-", verify_msg)
        rule_cb_msg = self.rule_engine.verify_last_rule_outcome(frame, snap)
        if rule_cb_msg:
            logger.warning("[%s | %s] %s", snap.state.value, snap.stage_text or "-", rule_cb_msg)

        settle_msg = self._check_animation_settling(frame, snap)
        if settle_msg is not None:
            if self.on_snapshot:
                self.on_snapshot(snap, self.stats, settle_msg)
            return snap, settle_msg

        # Track BOTH static stalls AND multi-step periodic action cycles (e.g. A->B->C->D repeating 3x with no progress!)
        # Include core progress tuple (gold, level, exp, pop, bench_cnt, equip_cnt) so normal rapid buy_exp / mining
        # that actually changes gold/exp/orbs NEVER falsely triggers AI fallback!
        cur_thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
        static_diff = (
            float(np.mean(np.abs(cur_thumb.astype(np.float32) - self._stall_prev_thumb.astype(np.float32))))
            if self._stall_prev_thumb is not None
            else 99.0
        )
        self._stall_prev_thumb = cur_thumb
        cur_progress = (
            snap.state.value,
            snap.stage_text,
            snap.gold,
            snap.level,
            snap.exp_current,
            snap.pop_current,
            len(snap.occupied_bench_slots),
            len(snap.occupied_equip_slots),
        )
        progress_unchanged = cur_progress == self._stall_prev_progress
        self._stall_prev_progress = cur_progress

        if (
            snap.state not in (ScreenState.BATTLE, ScreenState.LOBBY, ScreenState.UNKNOWN)
            and static_diff < 2.2
            and (snap.state != ScreenState.PREP_PHASE or progress_unchanged)
        ):
            self._stall_static_ticks += 1
        else:
            self._stall_static_ticks = 0
            if snap.state != ScreenState.UNKNOWN:
                self._ai_calls_this_stall = 0

        cycle_reason = (
            self._detect_periodic_action_cycle()
            if snap.state not in (ScreenState.BATTLE, ScreenState.LOBBY, ScreenState.UNKNOWN)
            else None
        )
        if self._stall_static_ticks >= 4 or cycle_reason is not None:
            stall_desc = (
                cycle_reason
                if cycle_reason is not None
                else f"状态 {snap.state.value} 连续 {self._stall_static_ticks} 帧画面静止且状态无变化(diff={static_diff:.1f})"
            )
            ai_msg = self._try_ai_recovery(frame, snap, stall_reason=stall_desc)
            if ai_msg is not None:
                self._stall_static_ticks = 0
                self._recent_action_keys.clear()
                self._recent_actions.append(ai_msg)
                if self.on_snapshot:
                    self.on_snapshot(snap, self.stats, ai_msg)
                return snap, ai_msg

        msg = self.handle_snapshot(snap)
        self._recent_actions.append(f"[{snap.state.value}|{snap.stage_text or '-'}] {msg}")
        if snap.state not in (ScreenState.BATTLE, ScreenState.UNKNOWN, ScreenState.LOBBY):
            self._recent_action_keys.append((f"{snap.state.value}:{msg[:28]}", cur_progress))
        else:
            self._recent_action_keys.clear()
        if self.on_snapshot:
            self.on_snapshot(snap, self.stats, msg)
        return snap, msg

    def _check_animation_settling(self, frame: np.ndarray, snap: GameSnapshot) -> Optional[str]:
        """
        Wait for UI transition / card-flip / popup slide animations to settle before clicking.
        Uses a fast 160x90 grayscale frame-to-frame motion diff plus a 1-frame settle gate
        whenever entering a new interactive modal/choice screen (capped at 2 frames so animated
        background particles never cause a stall).
        """
        thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
        motion = (
            float(np.mean(np.abs(thumb.astype(np.float32) - self._prev_motion_thumb.astype(np.float32))))
            if self._prev_motion_thumb is not None
            else 0.0
        )
        self._prev_motion_thumb = thumb

        if snap.state in (ScreenState.BATTLE, ScreenState.UNKNOWN):
            self._settle_waits = 0
            return None

        interactive_modals = (
            ScreenState.DIFFICULTY_SELECT,
            ScreenState.ENCOUNTER_INTRO,
            ScreenState.INVESTMENT_ENV,
            ScreenState.INVESTMENT_STRATEGY,
            ScreenState.PROTAGONIST_HALO,
            ScreenState.TEA_BREAK,
            ScreenState.EQUIPMENT_BOX,
            ScreenState.BOND_ACTION,
            ScreenState.SUPPLY_DRAFT,
            ScreenState.ENCOUNTER_CHOICE,
            ScreenState.REWARD_DROP,
            ScreenState.SETTLEMENT,
            ScreenState.DIALOG_CONFIRM,
        )
        just_entered_modal = snap.state != self._last_state and snap.state in interactive_modals
        is_moving = motion >= 5.5
        if (just_entered_modal or is_moving) and self._settle_waits < 2:
            self._settle_waits += 1
            if just_entered_modal:
                self._last_state = snap.state
                self._last_state_change_ts = time.monotonic()
            return f"等待动画结束：界面过渡中(变化值={motion:.1f})，稳定后再点击"

        self._settle_waits = 0
        return None

    def handle_snapshot(self, snap: GameSnapshot) -> str:
        """Pure FSM dispatch on a GameSnapshot (fully unit-testable offline)."""
        now = time.monotonic()
        if snap.state != self._last_state:
            self._last_state = snap.state
            self._last_state_change_ts = now
            # Only reset per-node streak when leaving combat; NEVER reset _battle_auto_confirmed_session
            # because Star Rail persists Auto-Battle ON across all nodes and matches!
            if snap.state in (ScreenState.PREP_PHASE, ScreenState.REWARD_DROP, ScreenState.SETTLEMENT):
                self._auto_battle_sent_for_node = False
                self._battle_no_auto_streak = 0
            if snap.state != ScreenState.PROTAGONIST_HALO:
                self._halo_step_attempts = 0
                self._halo_refreshes_this_modal = 0
            if snap.state != ScreenState.SUPPLY_DRAFT:
                self._supply_scan_texts.clear()
                self._supply_scan_cursor = None
            if snap.state != ScreenState.BOND_ACTION:
                self._bond_action_clicks = 0
            if snap.state != ScreenState.PREP_PHASE:
                self._start_battle_attempts_this_node = 0
                self._last_levelup_check = None

        if snap.stage_text and snap.stage_text != self._last_node_key:
            self._last_node_key = snap.stage_text
            if snap.plane > self._last_plane:
                self._last_plane = snap.plane
                if snap.plane >= 2:
                    # Allow newly rolled Plane 2/3 high-cost carries (e.g. 2-star 星神★阿哈 / 银狼) to upgrade non-protagonist slots
                    self._starter_board_slots = [3, 2, 1]
            self._refreshes_this_node = 0
            self._shop_checked_this_node = False
            self._shop_close_count_this_node = 0
            self._open_shop_attempts_this_node = 0
            self._start_battle_attempts_this_node = 0
            self._last_gold = None
            self._orb_clicks_this_node = 0
            self._last_orb_click = None
            self._ignored_orb_pts.clear()
            self._equip_attempts_this_node = 0
            self._bag_synth_names.clear()
            self._bag_synth_cursor = None
            self._bag_synth_done_this_node = False
            self._bag_synth_attempts_this_node = 0
            self._failed_synth_pairs.clear()
            self._recent_action_keys.clear()
            self._consumable_checked_this_node.clear()
            self._consumable_inspect_cursor = None
            self._supply_box_clicks_this_node = 0
            self._swapped_starters_this_node = 0
            self._carry_slot0_aligned_this_node = False
            self._sells_this_node = 0
            self._last_buy_attempt = None
            self._skipped_shop_slots.clear()
            self._last_deploy_attempt = None
            self._failed_deploy_bench.clear()
            self._tried_swap_bench.clear()
            self._unsellable_bench_slots.clear()
            self._last_sell_check = None
            self._refresh_locked_this_node = False
            self._last_refresh_shop_sig = None
            self._refresh_unchanged_streak = 0
            self._wrenched_this_node.clear()
            self._last_equip_sig = None
            self._last_equip_target = None
            self._inspected_equip_sig = None
            self._equip_slot_inspected = False
            self._inspected_equip_name = None
            self._inspected_equip_locked = False
            self._rec_query_target = None
            self._rec_query_patch = None
            self._rec_query_attempts = 0
            self._rejected_equip_targets.clear()
            self._skipped_equip_slots.clear()
            self._equip_slot_cursor = 0
            self._equip_target_cursor = 0
            self._auto_battle_sent_for_node = False
            self._battle_no_auto_streak = 0

        panic_hp_thresh = max(self.team.economy.panic_roll_hp, self.settings.a8_rank_rules.low_hp_panic_threshold)
        if snap.hp is not None:
            # 2-frame consecutive confirmation guard against single-frame low-HP OCR glitches (e.g. HP=9 on startup!)
            if snap.state == ScreenState.PREP_PHASE and snap.hp <= panic_hp_thresh:
                self._low_hp_streak += 1
                if self._low_hp_streak < 2:
                    safe_hp = (
                        self.stats.last_hp
                        if (self.stats.last_hp is not None and self.stats.last_hp > panic_hp_thresh)
                        else 80
                    )
                    logger.debug(
                        "单帧低血量 OCR=%d 暂不触发保命梭哈（需连续2帧确认，暂沿用 %d）",
                        snap.hp,
                        safe_hp,
                    )
                    snap.hp = safe_hp
                else:
                    self.stats.last_hp = snap.hp
            else:
                self._low_hp_streak = 0
                self.stats.last_hp = snap.hp
        elif self.stats.last_hp is not None:
            # Preserve last known HP when top bar is obscured (e.g. expanded top shop drawer)
            snap.hp = self.stats.last_hp
        if snap.level is not None:
            self._last_level = snap.level
        elif self._last_level is not None and snap.state == ScreenState.PREP_PHASE:
            snap.level = self._last_level
        if snap.is_max_level:
            self._level_capped_this_run = True
        elif self._level_capped_this_run:
            snap.is_max_level = True
        if snap.gold is not None and snap.state == ScreenState.PREP_PHASE:
            self._last_gold = snap.gold
        elif self._last_gold is not None and snap.state == ScreenState.PREP_PHASE and snap.shop_is_open:
            # Avoid 1-frame gold OCR drop when shop drawer just opened/refreshed causing open<->close jitter!
            snap.gold = self._last_gold
        if snap.stage_text:
            self.stats.last_stage = snap.stage_text
        self.stats.last_state = snap.state.value

        # --- Unified Hot-Reloadable Screen Rules (`config/screen_rules.json`) ---
        # Runs for BOTH built-in popup/overlay rules AND newly AI-learned rules immediately on frame 1 (zero 8s wait)!
        if self._rec_query_target is None and snap.state != ScreenState.BATTLE:
            matched_rule = self.rule_engine.match(snap, allow_builtin=True, allow_ai=True)
            if matched_rule is not None:
                return self._execute_screen_rule(snap, matched_rule)

        # --- State Handlers ---
        if snap.state == ScreenState.LOBBY:
            self._reset_run_state()
            if (
                not self.settings.runtime.auto_restart_loop and self.stats.runs_completed >= 1
            ) or (
                self.settings.runtime.max_runs > 0 and self.stats.runs_completed >= self.settings.runtime.max_runs
            ):
                self.stop()
                return f"已返回大厅且完成本轮对局（累计 {self.stats.runs_completed} 局），自动停止"
            self.stats.runs_started = max(self.stats.runs_started, self.stats.runs_completed + 1)
            self.actions.click_button(snap, "start_game", "start_battle_btn", label="进入标准博弈")
            return f"大厅界面：点击开始博弈（第 {self.stats.runs_started} 局）"

        if snap.state == ScreenState.DIFFICULTY_SELECT:
            self._reset_run_state()
            if (
                not self.settings.runtime.auto_restart_loop and self.stats.runs_completed >= 1
            ) or (
                self.settings.runtime.max_runs > 0 and self.stats.runs_completed >= self.settings.runtime.max_runs
            ):
                self.stop()
                return f"已回到难度选择页且完成本轮对局（累计 {self.stats.runs_completed} 局），自动停止"
            if self.stats.runs_started == 0:
                self.stats.runs_started = 1
            if "return_max_rank" in snap.action_buttons:
                self.actions.click_button(snap, "return_max_rank", label="点击返回最高职级")
                return "难度确认界面：检测到「返回最高职级」，先切换回最高职级"
            self.actions.click_button(snap, "confirm_start", "start_battle_btn", label="点击开始对局")
            return "难度确认界面：点击「开始对局」"

        if snap.state == ScreenState.ENCOUNTER_INTRO:
            if "confirm" in snap.action_buttons:
                self.actions.click_button(snap, "confirm", label="确认奇遇伙伴")
            else:
                self.actions.click_safe_blank(snap, label="跳过奇遇揭晓动画")
            return "奇遇伙伴界面：确认继续"

        if snap.state == ScreenState.BOND_ACTION:
            joined_bond = "".join(d.text for d in snap.raw_texts)
            # Single-choice console (e.g. Silver Wolf "我来当（？）策划" 骇入效果):
            # Guide-verified priority: 数据拷贝仪 (3★ 银狼引擎!) > 扑满病毒 (养猪刷钱) > 炫酷墨镜 (隐藏分增伤) > 病毒防火墙
            if any(k in joined_bond for k in ["我来当", "骇入", "孩入", "请选择一个"]):
                hack_priority = [
                    ("数据拷贝仪", 100),
                    ("获得更多", 95),
                    ("扑满病毒", 85),
                    ("炫酷墨镜", 70),
                    ("隐藏分", 65),
                    ("病毒防火墙", 40),
                ]
                pick = snap.choice_cards[0] if snap.choice_cards else None
                best_h_score = -1
                for c in snap.choice_cards:
                    c_score = 0
                    for kw, pts in hack_priority:
                        if kw in c.full_text:
                            c_score = max(c_score, pts)
                    if c_score > best_h_score:
                        best_h_score = c_score
                        pick = c
                if pick is not None:
                    self.client.click(*pick.center_px, label=f"选择银狼骇入改件[{pick.index}] {pick.title}")
                    time.sleep(0.35)
                if "confirm" in snap.action_buttons:
                    self.actions.click_button(snap, "confirm", label="确认骇入效果选择")
                return f"BOND_ACTION (银狼控制台): 依攻略优先选中「{pick.title if pick else '选项1'}」(score={best_h_score})并确认"

            # Dynamically distinguish 2-pick drawers (e.g. 梦境交织 共舞2人) vs 1-pick drawers (e.g. 奇兽花园 奇美拉 / 羁绊抉择)
            needs_two = any(
                k in joined_bond
                for k in ("共舞", "选择2", "选2", "2个角色", "2名", "2位", "0/2", "1/2", "2/2")
            )
            required_picks = 2 if needs_two else 1
            already_selected = [c for c in snap.choice_cards if not c.is_uncollected]
            unselected = [c for c in snap.choice_cards if c.is_uncollected]

            if (
                len(already_selected) >= required_picks
                or self._bond_action_clicks >= (4 if needs_two else 2)
            ) and "confirm" in snap.action_buttons:
                self._bond_action_clicks = 0
                self.actions.click_button(snap, "confirm", label="确认羁绊弹窗选择")
                return f"BOND_ACTION: 已满足选择条件(需选{required_picks}个)，点击「确认选择」"

            if required_picks == 1 and snap.choice_cards:
                # Guide-verified 1-pick scoring (奇兽花园 奇美拉 / 通用羁绊选择):
                # Priority: Carry/Team Exclusive Chimera > Economy/Growth (Plane 1-2) > Speed/Combo/Damage
                carry_set = set(self.team.carry_priority[:3])
                team_set = set(self.team.all_known_units())
                kw_weights = [
                    ("专属", 45),
                    ("升星", 45),
                    ("金币", 40 if snap.plane <= 2 else 20),
                    ("利息", 40 if snap.plane <= 2 else 15),
                    ("大胃袋", 38 if snap.plane <= 2 else 15),
                    ("经验", 35),
                    ("装备", 35),
                    ("星徽", 35),
                    ("速度", 32),
                    ("连击", 32),
                    ("倍率", 30),
                    ("伤害", 25),
                    ("充能", 25),
                ]
                pick = snap.choice_cards[0]
                best_b_score = -1
                for c in snap.choice_cards:
                    sc = 0
                    for h_nm in carry_set:
                        if h_nm and h_nm in c.full_text:
                            sc += 100
                    for h_nm in team_set - carry_set:
                        if h_nm and h_nm in c.full_text:
                            sc += 65
                    for kw, pts in kw_weights:
                        if kw in c.full_text:
                            sc += pts
                    if sc > best_b_score:
                        best_b_score = sc
                        pick = c
                self._bond_action_clicks += 1
                self.client.click(*pick.center_px, label=f"羁绊单选卡片[{pick.index}] {pick.title}")
                if "confirm" in snap.action_buttons:
                    time.sleep(0.22)
                    self.actions.click_button(snap, "confirm", label="确认羁绊单选")
                return f"BOND_ACTION (单选): 依攻略选中「{pick.title}」(score={best_b_score})并确认"

            if unselected:
                self._bond_action_clicks += 1
                card = unselected[0]
                self.client.click(*card.center_px, label=f"羁绊弹窗选择角色[{card.index}]")
                if len(already_selected) + 1 >= required_picks and "confirm" in snap.action_buttons:
                    time.sleep(0.22)
                    self.actions.click_button(snap, "confirm", label="确认羁绊共舞选择")
                return f"BOND_ACTION: 选中未选角色[{card.index}] ({card.center_px})"
            if "confirm" in snap.action_buttons:
                self._bond_action_clicks = 0
                self.actions.click_button(snap, "confirm", label="确认羁绊选择")
                return "BOND_ACTION: 已选齐角色，点击「确认选择」"
            self.actions.click_safe_blank(snap, label="关闭羁绊弹窗")
            return "BOND_ACTION: 点击空白关闭"

        if snap.state == ScreenState.ENCOUNTER_CHOICE:
            # Wait up to 2 frames if encounter cards are still fading in with empty OCR text
            readable_enc = sum(
                1 for c in snap.choice_cards if c.title.strip() or c.full_text.strip()
            )
            if readable_enc == 0 and self._choice_wait_count < 2:
                self._choice_wait_count += 1
                return "ENCOUNTER_CHOICE: 等待遭遇卡片文字渲染完成"
            self._choice_wait_count = 0
            # Always prefer lower-difficulty left option (遭遇其一) to keep HP >= 70 for +3 rank in A8-20!
            idx = 0
            title = (snap.choice_cards[0].title.strip() if snap.choice_cards else "") or "遭遇其一"
            self.actions.select_choice_card(snap, idx, reason=f"稳血优先选择低难遭遇「{title}」")
            return f"ENCOUNTER_CHOICE: 稳血优先选择「{title}」"

        if snap.state == ScreenState.PROTAGONIST_HALO:
            # Real S2 Protagonist Halo requires:
            # 1) DRAGGING our highest-priority carry from center grid into the center pedestal (0.500, 0.410)
            # 2) Selecting Left or Right Halo card (if halo not yet selected)
            # 3) Clicking 确认 (809, 795)
            front_grid_pts = [
                (0.418, 0.575),  # Frontline 0
                (0.473, 0.575),  # Frontline 1
                (0.527, 0.575),  # Frontline 2
                (0.582, 0.575),  # Frontline 3
            ]
            # Order frontline slots by tracked combat value so real carries (银狼/阿哈/砂金/花火) get Protagonist Halo first!
            ranked_front = sorted(
                range(len(front_grid_pts)),
                key=lambda idx: self.strategy.unit_board_value(
                    self._last_board_front_names.get(idx),
                    self._last_board_front_costs.get(idx, 1),
                    zone="front",
                ),
                reverse=True,
            )
            candidate_units = [front_grid_pts[i] for i in ranked_front] + [(0.395, 0.695)]
            ux, uy = candidate_units[self._halo_step_attempts % len(candidate_units)]
            unit_pt = (int(round(ux * snap.frame_width)), int(round(uy * snap.frame_height)))
            pedestal_pt = (int(round(0.500 * snap.frame_width)), int(round(0.410 * snap.frame_height)))
            joined_halo = "".join(d.text for d in snap.raw_texts)

            need_unit = ("尚未选择角色" in joined_halo) or ("尚未选择主角" in joined_halo)
            need_halo = (
                (not joined_halo)
                or ("和光环" in joined_halo)
                or ("尚未选择光环" in joined_halo)
                or ("选择光环" in joined_halo)
            )

            # Check gold-balanced 1G Halo refresh BEFORE dragging so we fish for S-tier cleanly first!
            if need_halo:
                refresh_plan = self.strategy.plan_halo_refresh(
                    snap,
                    refreshes_done_this_modal=self._halo_refreshes_this_modal,
                )
                if refresh_plan is not None:
                    r_idx, r_reason = refresh_plan
                    rx, ry = snap.halo_refresh_buttons[r_idx]
                    self._halo_refreshes_this_modal += 1
                    self.client.click(rx, ry, label=f"1G刷新主角光环槽[{r_idx}]")
                    return f"PROTAGONIST_HALO: {r_reason}"

            if need_unit or not need_halo:
                picked_slot = ranked_front[self._halo_step_attempts % len(ranked_front)]
                picked_name = self._last_board_front_names.get(picked_slot) or f"前排[{picked_slot}]"
                self.client.drag(unit_pt, pedestal_pt, duration=0.45, steps=18, label=f"拖拽{picked_name}到中央主角光环台")

            self._halo_step_attempts += 1
            if need_halo:
                idx, reason = self.strategy.choose_best_card(snap.state, snap.choice_cards)
                self.actions.select_choice_card(snap, idx, reason=reason)
                return f"PROTAGONIST_HALO (step {self._halo_step_attempts}): 拖入主角 + {reason}"

            self.actions.click_button(snap, "confirm", "confirm_choice_btn", label="确认主角光环")
            return f"PROTAGONIST_HALO (step {self._halo_step_attempts}): 已拖入主角角色并点击确认"

        if snap.state in (
            ScreenState.INVESTMENT_ENV,
            ScreenState.INVESTMENT_STRATEGY,
            ScreenState.TEA_BREAK,
            ScreenState.EQUIPMENT_BOX,
            ScreenState.SUPPLY_DRAFT,
        ):
            if snap.state == ScreenState.SUPPLY_DRAFT:
                # Record any newly revealed equipment/emblem tooltip text from the previously preview-clicked card
                if self._supply_scan_cursor is not None:
                    revealed = " ".join(
                        d.text
                        for d in snap.raw_texts
                        if StrategyEngine.has_known_equipment_text(d.text)
                    )
                    self._supply_scan_texts[self._supply_scan_cursor] = revealed

                valid_supply = [c for c in snap.choice_cards if c.full_text.strip()]
                already_has_item_text = any(
                    StrategyEngine.has_known_equipment_text(c.full_text) for c in valid_supply
                )
                # If supply cards only show icons without printed equipment names, scan each card once (no confirm click!)
                # so the game's preview tooltip reveals the exact equipment/emblem before we commit!
                if not already_has_item_text and len(valid_supply) >= 2:
                    unscanned = [c for c in valid_supply if c.index not in self._supply_scan_texts]
                    if unscanned:
                        next_card = unscanned[0]
                        self._supply_scan_cursor = next_card.index
                        self.client.click(
                            *next_card.center_px,
                            label=f"补给台预览槽位[{next_card.index}]读取附带装备",
                        )
                        return (
                            f"SUPPLY_DRAFT: 扫描槽位 {next_card.index + 1}/{len(valid_supply)} "
                            f"以识别附带装备/星徽"
                        )
                    # All slots scanned -> score with merged equipment/emblem info and confirm the true winner!
                    from dataclasses import replace

                    enriched_cards = [
                        replace(
                            c,
                            full_text=f"{c.full_text} {self._supply_scan_texts.get(c.index, '')}".strip(),
                        )
                        for c in snap.choice_cards
                    ]
                    idx, reason = self.strategy.choose_best_card(snap.state, enriched_cards)
                    self._supply_scan_cursor = None
                    self._supply_scan_texts.clear()
                    self.actions.select_choice_card(snap, idx, reason=reason)
                    return f"SUPPLY_DRAFT (装备扫描完成): {reason}"

                if any("已选择1/1" in d.text.replace(" ", "") for d in snap.raw_texts):
                    self.actions.click_button(snap, "confirm", "confirm_choice_btn", label="确认补给阶段选择")
                    return "SUPPLY_DRAFT: 已选中 1/1，直接点击确认领取"
            readable_cards = sum(1 for c in snap.choice_cards if c.full_text.strip())
            if snap.state == ScreenState.TEA_BREAK:
                # Tea Break sub-screens (e.g. after clicking 享用茶歇) may have 1 center action button (摇一摇/离开/继续)
                # or 0 OCR cards (animation / click-anywhere reward screen) — NEVER loop on empty slot 1!
                if readable_cards == 0:
                    if self._choice_wait_count < 2:
                        self._choice_wait_count += 1
                        return "TEA_BREAK: 等待茶歇界面/奖励动画渲染完成"
                    self._choice_wait_count += 1
                    if "confirm" in snap.action_buttons:
                        self.actions.click_button(snap, "confirm", label="茶歇子界面确认继续")
                        return "TEA_BREAK: 点击确认按钮推进茶歇界面"
                    if self._choice_wait_count >= 5:
                        self._choice_wait_count = 0
                        self.client.press_key("ESC", label="茶歇子界面超时，按 ESC 尝试返回")
                        return "TEA_BREAK: 茶歇空界面兜底按 ESC 返回"
                    # Alternate center-bottom and center clicks to advance shake/drink/continue prompts
                    cy_norm = 0.78 if (self._choice_wait_count % 2 == 1) else 0.52
                    self.client.click(
                        int(round(0.50 * snap.frame_width)),
                        int(round(cy_norm * snap.frame_height)),
                        label="点击茶歇中央推进/继续",
                    )
                    return "TEA_BREAK: 点击画面中央推进茶歇交互/领取"
                if readable_cards == 1:
                    self._choice_wait_count = 0
                    btn = next(c for c in snap.choice_cards if c.full_text.strip())
                    self.client.click(*btn.center_px, label=f"点击茶歇按钮「{btn.title}」")
                    return f"TEA_BREAK: 点击交互按钮「{btn.title}」"
            elif readable_cards < 2 and self._choice_wait_count < 2:
                self._choice_wait_count += 1
                return f"{snap.state.value}: 等待三选一翻牌动画完成 ({readable_cards}/3)"
            self._choice_wait_count = 0
            # On Investment Strategy, if ALL 3 cards are mediocre (<50 pts) and a card still has FREE '刷新次数1', roll the weakest card for free!
            if (
                snap.state == ScreenState.INVESTMENT_STRATEGY
                and snap.halo_refreshes_left > 0
                and snap.halo_refresh_buttons
            ):
                scored_strats = self.strategy.score_choice_cards(snap.state, snap.choice_cards)
                best_s = scored_strats[0][1]
                if best_s < 50.0:
                    for c_idx, _c_sc, _c_rsn in reversed(scored_strats):
                        if c_idx in snap.halo_refresh_buttons:
                            rx, ry = snap.halo_refresh_buttons[c_idx]
                            self.client.click(rx, ry, label=f"免费刷新较弱投资策略槽[{c_idx}]")
                            return f"INVESTMENT_STRATEGY: 三张策略偏弱(最高{best_s:.0f}<50)，免费刷新槽位 {c_idx + 1}"
            idx, reason = self.strategy.choose_best_card(snap.state, snap.choice_cards)
            self.actions.select_choice_card(snap, idx, reason=reason)
            return f"{snap.state.value}: {reason}"

        if snap.state == ScreenState.PREP_PHASE:
            # Track newly appeared bench slots after a shop buy & learn their crisp 1:1 portrait 1 frame later!
            cur_bench = set(snap.occupied_bench_slots)
            if self._pending_learn_slot is not None and self._last_frame is not None:
                learn_slot, learn_name = self._pending_learn_slot
                if learn_slot in cur_bench and learn_slot < len(self.bundle.layout.bench_slots):
                    pt = (
                        self.bundle.layout.bench_slots[learn_slot][0],
                        self.bundle.layout.bench_slots[learn_slot][1],
                    )
                    patch = extract_slot_portrait(self._last_frame, pt)
                    self.portrait_bank.learn(learn_name, patch)
                    snap.bench_unit_names[learn_slot] = learn_name
                self._pending_learn_slot = None

            if self._just_bought_unit:
                added = cur_bench - self._prev_bench_slots
                self._core_bench_slots.update(added)
                self._failed_deploy_bench.difference_update(added)
                if len(added) == 1 and self._pending_buy_unit_name:
                    new_slot = next(iter(added))
                    # Defer screenshot crop by 1 frame so the white buy-spawn sparkle animation has fully faded!
                    self._pending_learn_slot = (new_slot, self._pending_buy_unit_name)
                    self._confirmed_bench_names[new_slot] = self._pending_buy_unit_name
                    snap.bench_unit_names[new_slot] = self._pending_buy_unit_name
                self._just_bought_unit = False
                self._pending_buy_unit_name = None
            self._core_bench_slots.intersection_update(cur_bench)
            self._failed_deploy_bench.intersection_update(cur_bench)
            for b_i in list(self._confirmed_bench_names.keys()):
                if b_i not in cur_bench:
                    self._confirmed_bench_names.pop(b_i, None)
            for b_i, b_nm in snap.bench_unit_names.items():
                if b_nm:
                    self._confirmed_bench_names[b_i] = b_nm
            for b_i, b_nm in self._confirmed_bench_names.items():
                if b_i in cur_bench and b_i not in snap.bench_unit_names:
                    snap.bench_unit_names[b_i] = b_nm
            self._prev_bench_slots = cur_bench

            # Remember confirmed board identities across temporary 1-frame equip/halo sparkle flashes!
            # Enforce uniqueness: if a character is detected at a new slot, remove it from any stale slot.
            if not snap.shop_is_open:
                for idx in list(self._confirmed_front_names.keys()):
                    if idx not in snap.occupied_frontline_slots:
                        self._confirmed_front_names.pop(idx, None)
                for idx, nm in snap.frontline_unit_names.items():
                    for old_i, old_nm in list(self._confirmed_front_names.items()):
                        if old_nm == nm and old_i != idx:
                            self._confirmed_front_names.pop(old_i, None)
                    self._confirmed_front_names[idx] = nm
                for idx, nm in self._confirmed_front_names.items():
                    if idx in snap.occupied_frontline_slots and idx not in snap.frontline_unit_names:
                        snap.frontline_unit_names[idx] = nm

                for idx in list(self._confirmed_back_names.keys()):
                    if idx not in snap.occupied_backline_slots:
                        self._confirmed_back_names.pop(idx, None)
                for idx, nm in snap.backline_unit_names.items():
                    for old_i, old_nm in list(self._confirmed_back_names.items()):
                        if old_nm == nm and old_i != idx:
                            self._confirmed_back_names.pop(old_i, None)
                    self._confirmed_back_names[idx] = nm
                for idx, nm in self._confirmed_back_names.items():
                    if idx in snap.occupied_backline_slots and idx not in snap.backline_unit_names:
                        snap.backline_unit_names[idx] = nm

                self._last_board_front_names = dict(snap.frontline_unit_names)
                self._last_board_front_costs = dict(snap.frontline_unit_costs)

            # Check if previous wrench/swap on a board slot failed to take effect (e.g. Peppy 佩佩 with 3 locked emblems!):
            if not snap.shop_is_open and self._last_wrench_check is not None:
                w_front, w_slot, w_prev_cnt = self._last_wrench_check
                self._last_wrench_check = None
                cur_cnt = (
                    snap.frontline_item_counts.get(w_slot, 0)
                    if w_front
                    else snap.backline_item_counts.get(w_slot, 0)
                )
                if w_prev_cnt >= 1 and cur_cnt >= w_prev_cnt:
                    self._locked_board_slots.add((w_front, w_slot))
                    logger.info(
                        "检测到%s[%d]无法使用扳手拆装（如佩佩/固定星徽特殊位），本局跳过该格拆装与换阵",
                        "前台" if w_front else "后台",
                        w_slot,
                    )
            if not snap.shop_is_open and self._last_swap_check is not None:
                s_front, s_slot, s_prev_patch = self._last_swap_check
                self._last_swap_check = None
                if s_prev_patch is not None and self._last_frame is not None:
                    s_coords = (
                        self.bundle.layout.frontline_slots
                        if s_front
                        else (snap.active_backline_coords or self.bundle.layout.backline_slots)
                    )
                    if s_slot < len(s_coords):
                        cur_p = extract_slot_portrait(self._last_frame, (s_coords[s_slot][0], s_coords[s_slot][1]))
                        if cur_p is not None and float(np.mean(np.abs(cur_p.astype(float) - s_prev_patch.astype(float)))) < 4.5:
                            self._locked_board_slots.add((s_front, s_slot))
                            logger.info(
                                "检测到%s[%d]拖拽换阵未生效（不可替换特殊位），本局跳过该格换阵",
                                "前台" if s_front else "后台",
                                s_slot,
                            )

            # Check if previous bench sell failed (e.g. unsellable special mascot/bond unit or "无法出售" affix!)
            if self._last_sell_check is not None:
                prev_sell_idx, prev_sell_patch = self._last_sell_check
                self._last_sell_check = None
                if prev_sell_idx in cur_bench and prev_sell_patch is not None and self._last_frame is not None:
                    if prev_sell_idx < len(self.bundle.layout.bench_slots):
                        b_pt = self.bundle.layout.bench_slots[prev_sell_idx]
                        cur_bp = extract_slot_portrait(self._last_frame, (b_pt[0], b_pt[1]))
                        if cur_bp is not None and float(np.mean(np.abs(cur_bp.astype(float) - prev_sell_patch.astype(float)))) < 4.5:
                            self._unsellable_bench_slots.add(prev_sell_idx)
                            logger.info("检测到备战席[%d]无法出售（可能为不可出售特殊单位/词缀），本节点跳过出售该格", prev_sell_idx)

            # Check if previous bench->board deploy failed (e.g. duplicate of a character already on board!)
            if self._last_deploy_attempt is not None and not snap.shop_is_open and snap.pop_current is not None:
                prev_b_idx, prev_pop = self._last_deploy_attempt
                if snap.pop_current <= prev_pop and prev_b_idx in cur_bench:
                    self._failed_deploy_bench.add(prev_b_idx)
                    logger.info("备战席[%d] 上阵未生效（大概率与场上角色重名），本节点跳过该格", prev_b_idx)
                self._last_deploy_attempt = None

            # 0a. Open any briefcase / equipment box sitting inside the bench ("开启") first (even when shop is open!)
            if "open_bench_box" in snap.action_buttons:
                self.actions.click_button(snap, "open_bench_box", label="开启备战席武装箱")
                return "备战开箱：点击备战席中的「开启」箱子（同时腾出空位）"

            # 0b. Smart bench selling:
            #   - Emergency full (9/9 or "备战席已满"): sell highest sell-priority slot (protects 2★/3★, pairs 听牌, and top carries!)
            #   - Proactive cleanup (bench >= 7/9 while board is full): sell 1★ 1-cost off-team fillers for rolling space
            #   - Interest-bracket sell ("卖牌抠利息"): when gold is x9 (19/29/39/49 < cap), sell ONE 1★ 1-cost filler to hit next +1G interest!
            bench_full_toast = any("备战席已满" in d.text for d in snap.raw_texts)
            need_emergency_sell = (len(snap.occupied_bench_slots) >= 9 or bench_full_toast)
            board_at_cap = (
                snap.pop_current is not None
                and snap.pop_max is not None
                and snap.pop_current >= snap.pop_max
            )
            bench_name_counts: dict[str, int] = {}
            for _b_slot, _b_nm in snap.bench_unit_names.items():
                if _b_nm:
                    bench_name_counts[_b_nm] = bench_name_counts.get(_b_nm, 0) + 1
            # Proactive cleanup & interest-bracket selling:
            #   - Plane 2+: sell ANY recognized 1★ off-team card regardless of cost (e.g. 海瑟音/知更鸟/云璃)
            #     so off-team clutter NEVER clogs 8/9 bench slots during mid/late rolldowns!
            #   - Plane 1: sell recognized 1★ off-team cards (cost <= 2) or unrecognized 1★ 1-cost fillers.
            #   - Unrecognized portraits (name=None): keep strict cost <= 1 guard so 4/5-cost carries stay safe!
            off_team_bench = [
                b
                for b in snap.occupied_bench_slots
                if b not in self._core_bench_slots
                and b not in self._unsellable_bench_slots
                and not self.strategy.is_target_unit(snap.bench_unit_names.get(b))
                and snap.bench_unit_stars.get(b, 1) <= 1
                and (
                    (snap.bench_unit_names.get(b) is not None and (snap.plane >= 2 or snap.bench_unit_costs.get(b, 1) <= 2))
                    or (snap.bench_unit_names.get(b) is None and snap.bench_unit_costs.get(b, 1) <= 1)
                )
            ]
            need_proactive_sell = (
                bool(off_team_bench)
                and (
                    (not snap.shop_is_open and board_at_cap and len(snap.occupied_bench_slots) >= 7)
                    or (snap.shop_is_open and len(snap.occupied_bench_slots) >= 8)
                )
            )
            need_interest_sell = (
                not snap.shop_is_open
                and board_at_cap
                and snap.gold is not None
                and snap.gold < self.strategy.interest_cap_gold
                and (snap.gold % 10) == 9
                and bool(off_team_bench)
            )
            protected_bench_names = set(self.team.carry_priority[:2]) | set(self.team.economy.three_star_targets)
            emergency_candidates = [
                b
                for b in snap.occupied_bench_slots
                if b not in self._unsellable_bench_slots
                and snap.bench_unit_names.get(b) not in protected_bench_names
                and b not in self._core_bench_slots
                and not (snap.bench_unit_names.get(b) is None and snap.bench_unit_costs.get(b, 1) >= 4)
            ]
            # If bench is 9/9 with NO off-team fillers while the board STILL has an open population slot (e.g. 8/9),
            # close shop and deploy a hero to the board instead of selling ANY target unit!
            if (
                need_emergency_sell
                and not off_team_bench
                and snap.pop_current is not None
                and snap.pop_max is not None
                and snap.pop_current < snap.pop_max
            ):
                if snap.shop_is_open:
                    self._shop_close_count_this_node += 1
                    self.actions.close_shop(snap)
                    return f"备战满席腾位：备战席 9/9 但棋盘尚有空人口({snap.pop_current}/{snap.pop_max})，先收起商店上阵而非卖核心"
                need_emergency_sell = False

            max_sells_limit = 12 if need_emergency_sell else 4
            candidates = off_team_bench if not need_emergency_sell else (off_team_bench or emergency_candidates)
            if (
                (need_emergency_sell or need_proactive_sell or need_interest_sell)
                and candidates
                and self._sells_this_node < max_sells_limit
            ):
                sell_idx = max(
                    candidates,
                    key=lambda b: (
                        self.strategy.unit_sell_priority(
                            snap.bench_unit_names.get(b),
                            snap.bench_unit_costs.get(b, 1),
                            star_tier=snap.bench_unit_stars.get(b, 1),
                            is_pair=(
                                snap.bench_unit_names.get(b) is not None
                                and bench_name_counts.get(snap.bench_unit_names[b], 0) >= 2
                            ),
                        )
                        - (250.0 if b in self._core_bench_slots and b not in snap.bench_unit_names else 0.0)
                    ),
                )
                sell_name = snap.bench_unit_names.get(sell_idx) or f"非目标打工牌[{sell_idx}]"
                use_alt = (self._sells_this_node % 2) == 1
                self._sells_this_node += 1
                self._skipped_shop_slots.clear()
                self._core_bench_slots.discard(sell_idx)
                sell_patch = None
                if self._last_frame is not None and sell_idx < len(self.bundle.layout.bench_slots):
                    b_pt = self.bundle.layout.bench_slots[sell_idx]
                    sell_patch = extract_slot_portrait(self._last_frame, (b_pt[0], b_pt[1]))
                self._last_sell_check = (sell_idx, sell_patch)
                self.actions.sell_bench_unit(snap, sell_idx, use_alt_corner=use_alt)
                if need_emergency_sell:
                    reason_tag = "满席清位"
                elif need_interest_sell:
                    reason_tag = f"卖牌抠利息({snap.gold}G→{snap.gold + 1}G)"
                else:
                    reason_tag = "卖打工牌吃利息"
                return f"备战{reason_tag}：备战席 {len(snap.occupied_bench_slots)}/9，出售「{sell_name}」至{'左下' if use_alt else '右下'}角"

            # If we initiated a hero detail query on the previous frame but landed back on plain PREP_PHASE
            # (click missed or panel didn't open), clear the query target cleanly so it doesn't stall!
            if self._rec_query_target is not None:
                q_front, q_slot, q_name = self._rec_query_target
                q_key = f"{'F' if q_front else 'B'}{q_slot}"
                self._official_rec_cache.put([q_key] + ([q_name] if q_name else []), [], [])
                self._rec_query_target = None
                self._rec_query_patch = None
                self._rec_query_attempts = 0

            # Detect if an equipment/consumable/hero tooltip is currently open over the right side!
            equip_tooltip_open = any(
                k in d.text
                for d in snap.raw_texts
                for k in (
                    "简易装备",
                    "进阶装备",
                    "特权装备",
                    "专属装备",
                    "骇客改件",
                    "适配角色",
                    "合成公式",
                    "可合成列表",
                    "消耗品",
                    "当前持有",
                    "出售",
                    "终结技",
                )
            )

            # 0. PRIORITY #0: Confirm any open inline equipment-synthesis '[A]+[B]=[Res] [×] [✓]' bar!
            # Until the green ✓ is clicked, the entire prep UI (shop/start_battle) is locked!
            # Skip when an equipment tooltip (e.g. 武器大师) is open so green icon + tooltip portrait never false-triggers!
            if snap.synthesis_confirm_point is not None and not equip_tooltip_open:
                sx, sy = snap.synthesis_confirm_point
                self._last_equip_sig = None
                self._equip_slot_inspected = False
                self._inspected_equip_sig = None
                self._inspected_equip_name = None
                self._inspected_equip_locked = False
                self.client.click(sx, sy, label=f"点击合装确认绿色对勾 ({sx}, {sy})")
                return f"备战合装确认：检测到合成确认框，点击绿色对勾 ({sx}, {sy}) 完成合装"

            # 1. PRIORITY #1: Collect EVERY crystal ore (晶矿) on the right side for gold interest, items, and free units!
            # Skip loot-orb clicks whenever an equipment/consumable/hero tooltip is currently open over the right side!
            valid_orbs = [
                (ox, oy)
                for (ox, oy) in snap.loot_orb_points
                if not any(abs(ox - ix) <= 14 and abs(oy - iy) <= 14 for (ix, iy) in self._ignored_orb_pts)
            ]
            if not snap.shop_is_open and not equip_tooltip_open and valid_orbs and self._orb_clicks_this_node < 24:
                ox, oy = valid_orbs[0]
                if self._last_orb_click is not None and abs(ox - self._last_orb_click[0]) <= 14 and abs(oy - self._last_orb_click[1]) <= 14:
                    repeat_cnt = self._last_orb_click[2] + 1
                    if repeat_cnt >= 2:
                        self._ignored_orb_pts.append((ox, oy))
                        self._last_orb_click = None
                        valid_orbs = valid_orbs[1:]
                        if valid_orbs:
                            ox, oy = valid_orbs[0]
                            self._last_orb_click = (ox, oy, 1)
                        else:
                            ox = -1
                    else:
                        self._last_orb_click = (ox, oy, repeat_cnt)
                else:
                    self._last_orb_click = (ox, oy, 1)
                if ox >= 0:
                    # Batch-collect all currently detected crystal orbs in one pass (cuts 6x OCR waits down to <1s!)
                    batch_orbs = valid_orbs[: max(1, 24 - self._orb_clicks_this_node)]
                    picked = 0
                    for bx, by in batch_orbs:
                        if self.safety.stop_event.is_set() or self.safety.paused:
                            break
                        self._orb_clicks_this_node += 1
                        picked += 1
                        self.client.click(bx, by, label=f"拾取晶矿({self._orb_clicks_this_node}) ({bx}, {by})")
                    if picked > 1:
                        return f"备战采矿：连点拾取右侧 {picked} 颗晶矿 (首颗 {ox}, {oy})"
                    return f"备战采矿：拾取右侧晶矿 ({ox}, {oy})（剩余检测到 {len(valid_orbs)} 个）"

            # 1b. Open any golden equipment supply box (武装箱) sitting left of the infinite wrench!
            if not snap.shop_is_open and snap.has_supply_box and self._supply_box_clicks_this_node < 2:
                self._supply_box_clicks_this_node += 1
                bx = int(round(0.920 * snap.frame_width))
                by = int(round(0.150 * snap.frame_height))
                self.client.click(bx, by, label="开启武装箱补给")
                return "备战开箱：点击右上角黄金武装箱选取装备"

            board_names = set(snap.frontline_unit_names.values()) | set(snap.backline_unit_names.values())

            official_pos = (
                self.bundle.live_game_config.role_positions
                if self.bundle.live_game_config is not None
                else {}
            )

            # 2. PRIORITY #2: Auto-deploy bench units ranked by strategic value, strictly honoring official + visual FRONT/BACK role!
            if (
                not snap.shop_is_open
                and snap.occupied_bench_slots
                and snap.pop_current is not None
                and snap.pop_max is not None
                and snap.pop_current < snap.pop_max
            ):
                empty_front = [
                    i
                    for i in range(len(self.bundle.layout.frontline_slots))
                    if i not in snap.occupied_frontline_slots
                ]
                back_slot_count = len(snap.active_backline_coords or self.bundle.layout.backline_slots)
                empty_back = [
                    i
                    for i in range(back_slot_count)
                    if i not in snap.occupied_backline_slots
                ]
                eligible_bench = [
                    b
                    for b in snap.occupied_bench_slots
                    if b not in self._failed_deploy_bench
                    and (snap.bench_unit_names.get(b) is None or snap.bench_unit_names[b] not in board_names)
                ]

                def _physical_role(b_idx: int) -> str:
                    nm = snap.bench_unit_names.get(b_idx)
                    if nm and nm in official_pos:
                        return official_pos[nm]
                    return snap.bench_unit_roles.get(b_idx, "both")

                front_has_room = bool(empty_front)
                thin_frontline = len(snap.occupied_frontline_slots) < 2

                def _bench_plan_slot(b_idx: int) -> Optional[tuple[str, int]]:
                    nm = snap.bench_unit_names.get(b_idx)
                    return self.strategy.plan_slot_for_unit(
                        nm,
                        snap=snap,
                        physical_role=_physical_role(b_idx),
                        front_has_room=front_has_room,
                    )

                def _bench_role(b_idx: int) -> str:
                    nm = snap.bench_unit_names.get(b_idx)
                    phys = _physical_role(b_idx)
                    # Strictly honor active Main Plan's designated zone (late.frontline -> front;
                    # early/mid.frontline 'both' heroes -> front while frontline has open slots!)
                    plan_slot = _bench_plan_slot(b_idx)
                    if plan_slot is not None:
                        # Emergency thin-frontline safeguard: if frontline has <2 heroes and this hero is
                        # physically 'both' (e.g. 火花/绯英/千冶·刃), let them reinforce frontline!
                        if plan_slot[0] == "back" and thin_frontline and phys == "both" and front_has_room:
                            return "front"
                        return plan_slot[0]
                    return phys

                deploy_order = sorted(
                    eligible_bench,
                    key=lambda b: (
                        self.strategy.unit_board_value(
                            snap.bench_unit_names.get(b),
                            snap.bench_unit_costs.get(b, 1),
                            zone=_bench_role(b),
                        )
                        + (150.0 if b in self._core_bench_slots and b not in snap.bench_unit_names else 0.0)
                        + b * 0.1
                    ),
                    reverse=True,
                )

                need_front_mandatory = len(snap.occupied_frontline_slots) == 0
                has_front_or_both_on_bench = any(
                    _bench_role(b) in ("front", "both") or _physical_role(b) in ("front", "both")
                    for b in eligible_bench
                )
                if need_front_mandatory and has_front_or_both_on_bench:
                    # NEVER force a strict back-only hero (e.g. 真珠) into frontline when a front/both hero (e.g. 火花) is on bench!
                    deploy_order = sorted(
                        deploy_order,
                        key=lambda b: (
                            0
                            if _bench_role(b) in ("front", "both")
                            else (1 if _physical_role(b) in ("front", "both") else 2)
                        ),
                    )
                force_back_to_front = need_front_mandatory and not has_front_or_both_on_bench
                for bench_idx in deploy_order:
                    nm = snap.bench_unit_names.get(bench_idx)
                    role = _bench_role(bench_idx)
                    phys_role = _physical_role(bench_idx)
                    plan_slot = _bench_plan_slot(bench_idx)
                    b_label = nm or f"席[{bench_idx}]"
                    can_take_front = (
                        role in ("front", "both")
                        or (need_front_mandatory and phys_role in ("front", "both"))
                        or force_back_to_front
                    )
                    if can_take_front and empty_front:
                        # 1-to-1 Main-Plan slot match: place in exact late.frontline index when empty!
                        slot_idx = (
                            plan_slot[1]
                            if (plan_slot and plan_slot[0] == "front" and plan_slot[1] in empty_front)
                            else empty_front[0]
                        )
                        self._last_deploy_attempt = (bench_idx, snap.pop_current)
                        self._confirmed_bench_names.pop(bench_idx, None)
                        self.actions.drag_bench_to_board(snap, bench_idx, slot_idx, frontline=True)
                        return (
                            f"备战布阵：依主方案拖拽{b_label}(定位={role}) -> 空前台[{slot_idx}] "
                            f"(人口 {snap.pop_current}/{snap.pop_max})"
                        )
                    if role in ("back", "both") and empty_back:
                        # 1-to-1 Main-Plan slot match: place in exact late.backline index when empty!
                        slot_idx = (
                            plan_slot[1]
                            if (plan_slot and plan_slot[0] == "back" and plan_slot[1] in empty_back)
                            else empty_back[0]
                        )
                        self._last_deploy_attempt = (bench_idx, snap.pop_current)
                        self._confirmed_bench_names.pop(bench_idx, None)
                        self.actions.drag_bench_to_board(snap, bench_idx, slot_idx, frontline=False)
                        return (
                            f"备战布阵：依主方案拖拽{b_label}(定位={role}) -> 空后台[{slot_idx}] "
                            f"(人口 {snap.pop_current}/{snap.pop_max})"
                        )

            # 2a-0. Align #1 Late Main Carry strictly to their exact 1-to-1 late frontline slot (usually leftmost [0])!
            top_carry = self.team.carry_priority[0] if self.team.carry_priority else None
            top_carry_slot = self.strategy.plan_slot_for_unit(top_carry)
            if (
                not snap.shop_is_open
                and not self._carry_slot0_aligned_this_node
                and top_carry
                and top_carry_slot is not None
                and top_carry_slot[0] == "front"
                and top_carry_slot[1] < len(self.bundle.layout.frontline_slots)
                and snap.frontline_unit_names.get(top_carry_slot[1]) != top_carry
            ):
                dst_idx = top_carry_slot[1]
                carry_front_idx = next(
                    (i for i in snap.occupied_frontline_slots if i != dst_idx and snap.frontline_unit_names.get(i) == top_carry),
                    None,
                )
                if carry_front_idx is not None:
                    self._carry_slot0_aligned_this_node = True
                    old_dst_nm = self._confirmed_front_names.pop(dst_idx, None)
                    self._confirmed_front_names[dst_idx] = top_carry
                    if old_dst_nm:
                        self._confirmed_front_names[carry_front_idx] = old_dst_nm
                    else:
                        self._confirmed_front_names.pop(carry_front_idx, None)
                    src_pt = self.bundle.layout.point_to_px(
                        self.bundle.layout.frontline_slots[carry_front_idx], snap.frame_width, snap.frame_height
                    )
                    dst_pt = self.bundle.layout.point_to_px(
                        self.bundle.layout.frontline_slots[dst_idx], snap.frame_width, snap.frame_height
                    )
                    self.client.drag(src_pt, dst_pt, label=f"将大后期主C「{top_carry}」移至前排[{dst_idx}]号位")
                    return f"备战主C归位：按大后期主方案将主C「{top_carry}」从前台[{carry_front_idx}]移至前排[{dst_idx}]号位"

            # 2a. Self-heal any strictly 'back'-only unit (e.g. 真珠/爻光/知更鸟) sitting in frontline!
            # NOTE: Physically 'both' heroes (e.g. 火花/绯英) standing in frontline during early/mid are NOT
            # misplaced — they legitimately hold the frontline until late.frontline heroes fill all 4 slots (2b)!
            known_front_units = set(self.team.phases["late"].frontline) | set(self.team.carry_priority[:2])
            misplaced_front = [
                i
                for i in snap.occupied_frontline_slots
                if (
                    snap.frontline_unit_roles.get(i) == "back"
                    or official_pos.get(snap.frontline_unit_names.get(i) or "") == "back"
                )
                and snap.frontline_unit_names.get(i) not in known_front_units
            ]
            if not snap.shop_is_open and misplaced_front and self._swapped_starters_this_node < 5:
                back_slot_count = len(snap.active_backline_coords or self.bundle.layout.backline_slots)
                empty_back_heal = [
                    i for i in range(back_slot_count) if i not in snap.occupied_backline_slots
                ]
                # Gather eligible bench frontline replacements first (when board_at_cap, swapping puts a frontline carry
                # straight onto the board in 1 move instead of leaving pop capped!)
                front_candidates: list[int] = []
                if snap.occupied_bench_slots:
                    strict_front = [
                        b
                        for b in snap.occupied_bench_slots
                        if (
                            (
                                self.strategy.plan_slot_for_unit(
                                    snap.bench_unit_names.get(b),
                                    snap=snap,
                                    physical_role=official_pos.get(snap.bench_unit_names.get(b) or "")
                                    or snap.bench_unit_roles.get(b, "both"),
                                    front_has_room=True,
                                )
                                or (None, 0)
                            )[0]
                            == "front"
                            or official_pos.get(snap.bench_unit_names.get(b) or "") == "front"
                            or snap.bench_unit_roles.get(b) == "front"
                        )
                        and (snap.bench_unit_names.get(b) is None or snap.bench_unit_names[b] not in board_names)
                    ]
                    both_front = [
                        b
                        for b in snap.occupied_bench_slots
                        if b not in strict_front
                        and (
                            official_pos.get(snap.bench_unit_names.get(b) or "") == "both"
                            or snap.bench_unit_roles.get(b) == "both"
                        )
                        and (snap.bench_unit_names.get(b) is None or snap.bench_unit_names[b] not in board_names)
                    ]
                    strict_front.sort(
                        key=lambda b: self.strategy.unit_board_value(snap.bench_unit_names.get(b), snap.bench_unit_costs.get(b, 1), "front"),
                        reverse=True,
                    )
                    both_front.sort(
                        key=lambda b: self.strategy.unit_board_value(snap.bench_unit_names.get(b), snap.bench_unit_costs.get(b, 1), "front"),
                        reverse=True,
                    )
                    front_candidates = strict_front + both_front

                if board_at_cap and front_candidates:
                    b_idx = front_candidates[0]
                    f_idx = misplaced_front[0]
                    self._swapped_starters_this_node += 1
                    self._confirmed_front_names.pop(f_idx, None)
                    self._confirmed_bench_names.pop(b_idx, None)
                    b_label = snap.bench_unit_names.get(b_idx) or f"前台角色[{b_idx}]"
                    f_label = snap.frontline_unit_names.get(f_idx) or f"前台[{f_idx}]"
                    self.actions.drag_bench_to_board(snap, b_idx, f_idx, frontline=True)
                    return f"备战纠错：检测到「{f_label}」错位在前台[{f_idx}]，用主方案前排「{b_label}」直接替换"

                # Direct move to exact 1-to-1 empty backline slot when board has room or no bench frontline replacement exists!
                if empty_back_heal and len(snap.occupied_frontline_slots) >= 2:
                    f_idx = misplaced_front[0]
                    f_nm = snap.frontline_unit_names.get(f_idx)
                    p_slot = self.strategy.plan_slot_for_unit(f_nm)
                    b_dst = (
                        p_slot[1]
                        if (p_slot and p_slot[0] == "back" and p_slot[1] in empty_back_heal)
                        else empty_back_heal[0]
                    )
                    self._swapped_starters_this_node += 1
                    self._confirmed_front_names.pop(f_idx, None)
                    f_pt = self.bundle.layout.point_to_px(
                        self.bundle.layout.frontline_slots[f_idx], snap.frame_width, snap.frame_height
                    )
                    back_coords = snap.active_backline_coords or self.bundle.layout.backline_slots
                    b_pt = self.bundle.layout.point_to_px(
                        back_coords[b_dst], snap.frame_width, snap.frame_height
                    )
                    f_label = f_nm or f"前台[{f_idx}]"
                    self.client.drag(f_pt, b_pt, label=f"将错位后台角色「{f_label}」移至空后台[{b_dst}]")
                    return f"备战纠错：检测到「{f_label}」错位在前台[{f_idx}]，直接移回空后台[{b_dst}]"

                if front_candidates:
                    b_idx = front_candidates[0]
                    f_idx = misplaced_front[0]
                    self._swapped_starters_this_node += 1
                    self._confirmed_front_names.pop(f_idx, None)
                    self._confirmed_bench_names.pop(b_idx, None)
                    b_label = snap.bench_unit_names.get(b_idx) or f"前台角色[{b_idx}]"
                    self.actions.drag_bench_to_board(snap, b_idx, f_idx, frontline=True)
                    return f"备战纠错：检测到前台[{f_idx}]红标错位，用备战席「{b_label}」替换"

            # 2a-1. Active Frontline Reinforce: if frontline has empty slots while a phase-designated frontline
            # 'both' hero (e.g. 火花 / 绯英 in early/mid) — or any 'both' hero when frontline has <2 units — is
            # sitting in the backline, promote them directly to an empty frontline slot!
            empty_front_2a1 = [
                i
                for i in range(len(self.bundle.layout.frontline_slots))
                if i not in snap.occupied_frontline_slots
            ]
            if (
                not snap.shop_is_open
                and empty_front_2a1
                and snap.occupied_backline_slots
                and self._swapped_starters_this_node < 4
            ):
                cur_phase_front = set(self.strategy.desired_units_for_phase(self.strategy.current_phase_key(snap))[0])
                late_front_all = set(self.team.phases["late"].frontline)
                thin_front_now = len(snap.occupied_frontline_slots) < 2
                promotable_back = []
                for b_slot in snap.occupied_backline_slots:
                    b_nm = snap.backline_unit_names.get(b_slot)
                    b_phys = official_pos.get(b_nm, "back") if b_nm else "back"
                    if b_phys not in ("front", "both"):
                        continue
                    want_front = (
                        (b_nm in late_front_all)
                        or (b_nm in cur_phase_front)
                        or (thin_front_now and b_phys == "both")
                    )
                    if want_front:
                        promotable_back.append((b_slot, b_nm, b_phys))
                if promotable_back:
                    promotable_back.sort(
                        key=lambda item: (
                            0 if item[1] in late_front_all else (1 if item[1] in cur_phase_front else 2),
                            -self.strategy.unit_board_value(item[1], snap.backline_unit_costs.get(item[0], 1), zone="front"),
                        )
                    )
                    b_src, b_nm, b_phys = promotable_back[0]
                    p_slot = self.strategy.plan_slot_for_unit(
                        b_nm, snap=snap, physical_role=b_phys, front_has_room=True
                    )
                    f_dst = (
                        p_slot[1]
                        if (p_slot and p_slot[0] == "front" and p_slot[1] in empty_front_2a1)
                        else empty_front_2a1[0]
                    )
                    self._swapped_starters_this_node += 1
                    self._confirmed_back_names.pop(b_src, None)
                    if b_nm:
                        self._confirmed_front_names[f_dst] = b_nm
                    back_coords_2a1 = snap.active_backline_coords or self.bundle.layout.backline_slots
                    b_pt = self.bundle.layout.point_to_px(
                        back_coords_2a1[b_src], snap.frame_width, snap.frame_height
                    )
                    f_pt = self.bundle.layout.point_to_px(
                        self.bundle.layout.frontline_slots[f_dst], snap.frame_width, snap.frame_height
                    )
                    b_lbl = b_nm or f"后台[{b_src}]"
                    self.client.drag(b_pt, f_pt, label=f"前排补位：将「{b_lbl}」从后台[{b_src}]提至空前台[{f_dst}]")
                    return f"备战前排补位：前台空缺，将前后台通用角色「{b_lbl}」从后台[{b_src}]提至空前台[{f_dst}]"

            # 2b. Value-driven board upgrade & Main-Carry Slot Liberation (BOTH Frontline & Backline!):
            # Runs whenever board is at pop_max OR frontline is 4/4 full so a Main Carry / Late Frontline hero
            # sitting on bench NEVER gets blocked behind a full frontline or early-frontline 'both' bridge hero!
            front_is_full = len(snap.occupied_frontline_slots) >= len(self.bundle.layout.frontline_slots)
            back_slot_count_2b = len(snap.active_backline_coords or self.bundle.layout.backline_slots)
            empty_back_2b = [i for i in range(back_slot_count_2b) if i not in snap.occupied_backline_slots]
            if (
                not snap.shop_is_open
                and front_is_full
                and not board_at_cap
                and empty_back_2b
                and snap.occupied_bench_slots
                and self._swapped_starters_this_node < 4
            ):
                # If frontline is 4/4 full while backline has an empty slot and a late.frontline / Main Carry sits on bench,
                # move a non-late-frontline 'both' hero (e.g. 火花/绯英) from frontline -> exact late.backline slot!
                late_front_wanted = set(self.team.phases["late"].frontline) | set(self.team.carry_priority[:3])
                bench_front_carry = next(
                    (
                        b
                        for b in snap.occupied_bench_slots
                        if b not in self._failed_deploy_bench
                        and snap.bench_unit_names.get(b) in late_front_wanted
                        and snap.bench_unit_names.get(b) not in board_names
                        and (
                            official_pos.get(snap.bench_unit_names.get(b) or "")
                            or snap.bench_unit_roles.get(b, "both")
                        )
                        in ("front", "both")
                    ),
                    None,
                )
                if bench_front_carry is not None:
                    shiftable_front = [
                        i
                        for i in snap.occupied_frontline_slots
                        if snap.frontline_unit_names.get(i) not in late_front_wanted
                        and not (i == 0 and snap.frontline_unit_names.get(i) is None)
                        and (
                            official_pos.get(snap.frontline_unit_names.get(i) or "")
                            or snap.frontline_unit_roles.get(i, "both")
                        )
                        in ("both", "back")
                    ]
                    if shiftable_front:
                        late_back_set = set(self.team.phases["late"].backline)
                        shiftable_front.sort(
                            key=lambda i: (
                                0 if snap.frontline_unit_names.get(i) in late_back_set else 1,
                                self.strategy.unit_board_value(
                                    snap.frontline_unit_names.get(i),
                                    snap.frontline_unit_costs.get(i, 1),
                                    zone="front",
                                ),
                            )
                        )
                        f_src = shiftable_front[0]
                        f_nm_src = snap.frontline_unit_names.get(f_src)
                        p_slot_back = self.strategy.plan_slot_for_unit(f_nm_src)
                        b_dst = (
                            p_slot_back[1]
                            if (p_slot_back and p_slot_back[0] == "back" and p_slot_back[1] in empty_back_2b)
                            else empty_back_2b[0]
                        )
                        self._swapped_starters_this_node += 1
                        self._confirmed_front_names.pop(f_src, None)
                        if f_nm_src:
                            self._confirmed_back_names[b_dst] = f_nm_src
                        f_pt = self.bundle.layout.point_to_px(
                            self.bundle.layout.frontline_slots[f_src], snap.frame_width, snap.frame_height
                        )
                        back_coords_2b = snap.active_backline_coords or self.bundle.layout.backline_slots
                        b_pt = self.bundle.layout.point_to_px(
                            back_coords_2b[b_dst], snap.frame_width, snap.frame_height
                        )
                        f_lbl = f_nm_src or f"前台[{f_src}]"
                        c_lbl = snap.bench_unit_names.get(bench_front_carry) or "大后期前排"
                        self.client.drag(f_pt, b_pt, label=f"腾出前排给「{c_lbl}」：将「{f_lbl}」退回空后台[{b_dst}]")
                        return f"备战腾位：为备战席大后期前排「{c_lbl}」腾出前排，将「{f_lbl}」退回空后台[{b_dst}]"

            if (
                not snap.shop_is_open
                and (board_at_cap or front_is_full)
                and snap.occupied_bench_slots
                and self._swapped_starters_this_node < 4
            ):
                upgrade_plan = self._find_best_board_upgrade(
                    snap, board_names, only_front=(not board_at_cap and front_is_full)
                )
                if upgrade_plan is not None:
                    is_front, bench_idx, board_idx, b_label, out_label = upgrade_plan
                    item_cnt = (
                        snap.frontline_item_counts.get(board_idx, 0)
                        if is_front
                        else snap.backline_item_counts.get(board_idx, 0)
                    )
                    if (
                        item_cnt >= 1
                        and not (is_front and board_idx == 0)
                        and (is_front, board_idx) not in self._wrenched_this_node
                    ):
                        self._wrenched_this_node.add((is_front, board_idx))
                        self._rejected_equip_targets.discard((is_front, board_idx))
                        self._last_wrench_check = (is_front, board_idx, item_cnt)
                        self.actions.wrench_unit(snap, board_idx, frontline=is_front)
                        zone_str = "前台" if is_front else "后台"
                        return f"备战拆装：换阵前先用免费扳手扒下{zone_str}[{board_idx}]({out_label})的 {item_cnt} 件装备"
                    self._core_bench_slots.discard(bench_idx)
                    self._tried_swap_bench.add(bench_idx)
                    self._swapped_starters_this_node += 1
                    # Snapshot board portrait before swap so immovable mascot slots (e.g. Peppy) are detected if unchanged!
                    sw_patch = None
                    if self._last_frame is not None:
                        sw_coords = (
                            self.bundle.layout.frontline_slots
                            if is_front
                            else (snap.active_backline_coords or self.bundle.layout.backline_slots)
                        )
                        if board_idx < len(sw_coords):
                            sw_patch = extract_slot_portrait(
                                self._last_frame, (sw_coords[board_idx][0], sw_coords[board_idx][1])
                            )
                    self._last_swap_check = (is_front, board_idx, sw_patch)
                    # Update confirmed identity cache on intentional swap
                    if is_front:
                        self._confirmed_front_names.pop(board_idx, None)
                    else:
                        self._confirmed_back_names.pop(board_idx, None)
                    self.actions.drag_bench_to_board(snap, bench_idx, board_idx, frontline=is_front)
                    zone_str = "前台" if is_front else "后台"
                    return f"备战换阵：用高优先核心「{b_label}」替换{zone_str}[{board_idx}]({out_label})"

                # Cross-zone transition (Plane 2+ or any full board with 1★ off-team filler on the opposite zone):
                # e.g. 2-7 has 1★ off-team 波提欧/流萤 in frontline while team hero 千冶·刃 / 爻光 waits on bench!
                if board_at_cap:
                    cross_plan = self._find_cross_zone_upgrade(snap, board_names)
                    if cross_plan is not None:
                        c_action, is_f_out, board_idx, bench_idx, b_label, out_label = cross_plan
                        item_cnt = (
                            snap.frontline_item_counts.get(board_idx, 0)
                            if is_f_out
                            else snap.backline_item_counts.get(board_idx, 0)
                        )
                        if (
                            item_cnt >= 1
                            and (is_f_out, board_idx) not in self._wrenched_this_node
                        ):
                            self._wrenched_this_node.add((is_f_out, board_idx))
                            self._rejected_equip_targets.discard((is_f_out, board_idx))
                            self.actions.wrench_unit(snap, board_idx, frontline=is_f_out)
                            zone_str = "前台" if is_f_out else "后台"
                            return f"备战拆装：跨区换阵前先用免费扳手扒下{zone_str}[{board_idx}]({out_label})的 {item_cnt} 件装备"
                        self._swapped_starters_this_node += 1
                        if c_action == "direct_swap":
                            self._core_bench_slots.discard(bench_idx)
                            self._tried_swap_bench.add(bench_idx)
                            if is_f_out:
                                self._confirmed_front_names.pop(board_idx, None)
                            else:
                                self._confirmed_back_names.pop(board_idx, None)
                            self.actions.drag_bench_to_board(snap, bench_idx, board_idx, frontline=is_f_out)
                            zone_str = "前台" if is_f_out else "后台"
                            return f"备战跨区换阵：用通用体系核心「{b_label}」替换{zone_str}[{board_idx}]打工牌({out_label})"
                        # c_action == "bench_filler": drag off-team filler down to empty bench slot so next tick deploys team hero!
                        empty_bench_slots = [
                            i for i in range(len(self.bundle.layout.bench_slots)) if i not in snap.occupied_bench_slots
                        ]
                        if empty_bench_slots:
                            b_dst = empty_bench_slots[0]
                            if is_f_out:
                                self._confirmed_front_names.pop(board_idx, None)
                                src_coords = self.bundle.layout.frontline_slots
                            else:
                                self._confirmed_back_names.pop(board_idx, None)
                                src_coords = snap.active_backline_coords or self.bundle.layout.backline_slots
                            src_pt = self.bundle.layout.point_to_px(src_coords[board_idx], snap.frame_width, snap.frame_height)
                            dst_pt = self.bundle.layout.point_to_px(
                                self.bundle.layout.bench_slots[b_dst], snap.frame_width, snap.frame_height
                            )
                            zone_str = "前台" if is_f_out else "后台"
                            self.client.drag(src_pt, dst_pt, label=f"下掉{zone_str}打工牌「{out_label}」腾人口给「{b_label}」")
                            return f"备战跨区换阵：先将{zone_str}[{board_idx}]打工牌「{out_label}」下回备战席，腾人口上体系卡「{b_label}」"

            # 3a. Free Wrench Transfer: if an off-team filler on board holds items while a Main Carry has <3 items, strip the filler!
            if not snap.shop_is_open:
                wrench_target = self._find_filler_to_wrench_for_carry(snap)
                if wrench_target is not None:
                    is_front, filler_slot, carry_label = wrench_target
                    self._wrenched_this_node.add((is_front, filler_slot))
                    self.actions.wrench_unit(snap, filler_slot, frontline=is_front)
                    zone_str = "前台" if is_front else "后台"
                    return f"备战拆装：用免费扳手回收{zone_str}[{filler_slot}]打工牌装备，准备集中给主C「{carry_label}」"

            # 3b. PRIORITY #3: Smart multi-slot equipment distribution!
            # - Frontline carries (incl. front[0] Protagonist/银狼) ALWAYS prioritized before backline fillers
            # - If an item fails to equip (3/3 full OR character-exclusive item like 数据拷贝仪 tried on wrong hero!),
            #   automatically cycle to the next board unit; if none accept it, advance to equip[slot+1] so a stuck
            #   exclusive item or voucher never blocks equipping the rest of the bag!
            equip_slots = snap.occupied_equip_slots or ([0] if snap.has_unequipped_item_slot0 else [])
            avail_equip_slots = [s for s in equip_slots if s < 3 and s not in self._skipped_equip_slots]
            if avail_equip_slots and self._equip_slot_cursor not in avail_equip_slots:
                self._equip_slot_cursor = avail_equip_slots[0]
                self._equip_target_cursor = 0
                self._last_equip_sig = None
                self._last_equip_target = None
                self._inspected_equip_sig = None
                self._equip_slot_inspected = False
                self._inspected_equip_name = None
                self._inspected_equip_locked = False
                self._rejected_equip_targets.clear()
            if (
                not snap.shop_is_open
                and avail_equip_slots
                and self._equip_slot_cursor in avail_equip_slots
                and self._equip_attempts_this_node < 12
            ):
                slot_pt = (
                    self.bundle.layout.equipment_slots[self._equip_slot_cursor][0],
                    self.bundle.layout.equipment_slots[self._equip_slot_cursor][1],
                )
                cur_sig = compute_patch_signature(self._last_frame, slot_pt) if self._last_frame is not None else None
                cannot_equip_toast = any(
                    k in d.text for d in snap.raw_texts for k in ("当前无法穿戴", "无法穿戴", "无法装备")
                )
                if cannot_equip_toast:
                    # Game explicitly said this item cannot be worn by that hero (e.g. character-exclusive item or voucher!)
                    if self._last_equip_target is not None:
                        self._rejected_equip_targets.add(self._last_equip_target)
                    self._equip_target_cursor += 1
                elif cur_sig is not None and self._last_equip_sig is not None:
                    diff = float(np.mean(np.abs(cur_sig.astype(float) - self._last_equip_sig.astype(float))))
                    if diff < 3.5:
                        # Item did NOT move -> unit is 3/3 full or wrong exclusive owner -> remember & skip this target!
                        if self._last_equip_target is not None:
                            self._rejected_equip_targets.add(self._last_equip_target)
                        self._equip_target_cursor += 1
                    else:
                        # Item successfully equipped! Reset to top of bag & re-evaluate remaining items cleanly!
                        self._equip_slot_cursor = avail_equip_slots[0]
                        slot_pt = (
                            self.bundle.layout.equipment_slots[self._equip_slot_cursor][0],
                            self.bundle.layout.equipment_slots[self._equip_slot_cursor][1],
                        )
                        cur_sig = compute_patch_signature(self._last_frame, slot_pt) if self._last_frame is not None else None
                        self._equip_target_cursor = 0
                        self._last_equip_sig = None
                        self._last_equip_target = None
                        self._inspected_equip_sig = None
                        self._equip_slot_inspected = False
                        self._inspected_equip_name = None
                        self._inspected_equip_locked = False
                        self._bag_synth_names.clear()
                        self._bag_synth_cursor = None
                        self._bag_synth_done_this_node = False

                # Active Multi-Slot In-Bag Equipment Synthesis & Priority Ordering:
                # When >= 2 real items sit in the bag, inspect up to the first 3 slots once to:
                #   1. Craft BIS finished items IN-BAG (plan_equipment_synthesis) before dragging components;
                #   2. Prioritize Silver Wolf Exclusives (数据拷贝仪) & finished BIS items BEFORE basic components!
                if (
                    self._last_frame is not None
                    and self._equip_slot_cursor == avail_equip_slots[0]
                    and not self._bag_synth_done_this_node
                    and len(avail_equip_slots) >= 2
                ):
                    if self._bag_synth_cursor is not None:
                        _hdr = [
                            d.text
                            for d in snap.raw_texts
                            if 0.65 <= d.center_norm[0] <= 0.94 and 0.10 <= d.center_norm[1] <= 0.24
                        ]
                        _found_nm = StrategyEngine.extract_item_name_from_texts(_hdr) or ""
                        self._bag_synth_names[self._bag_synth_cursor] = _found_nm
                        self._bag_synth_cursor = None

                    scan_targets = avail_equip_slots[:3]
                    missing_slots = [s for s in scan_targets if s not in self._bag_synth_names]
                    if missing_slots:
                        next_s = missing_slots[0]
                        self._bag_synth_cursor = next_s
                        _spt = (
                            self.bundle.layout.equipment_slots[next_s][0],
                            self.bundle.layout.equipment_slots[next_s][1],
                        )
                        _sx, _sy = self.bundle.layout.point_to_px(_spt, snap.frame_width, snap.frame_height)
                        self.client.click(_sx, _sy, label=f"背包合装预检：查看槽位[{next_s}]装备名")
                        return f"备战背包识装：检查槽位 [{next_s}] 以寻找可合成核心装备"

                    known_bag = [(idx, nm) for idx, nm in sorted(self._bag_synth_names.items()) if nm]
                    synth_plan = (
                        self.strategy.plan_equipment_synthesis(known_bag)
                        if self._bag_synth_attempts_this_node < 2
                        else None
                    )
                    if synth_plan is not None and synth_plan in self._failed_synth_pairs:
                        synth_plan = None
                    if synth_plan is not None:
                        sa, sb, res_name = synth_plan
                        self._bag_synth_attempts_this_node += 1
                        self._failed_synth_pairs.add(synth_plan)
                        self._equip_attempts_this_node += 1
                        self._bag_synth_names.clear()
                        self._bag_synth_cursor = None
                        self._last_equip_sig = None
                        self._equip_slot_inspected = False
                        self._inspected_equip_name = None
                        self._inspected_equip_locked = False
                        self.actions.synthesize_equipment(snap, sa, sb, res_name)
                        return f"备战背包合装：在背包内直接合成核心装备「{res_name}」(槽{sa}+槽{sb})"

                    # No synthesis pair -> pick HIGHEST-PRIORITY bag item first:
                    # Tier 0: Silver Wolf exclusive (数据拷贝仪) when 银狼lv999 is on board
                    # Tier 1: Finished / Privilege BIS items (e.g. 高周波电锯, 永动机)
                    # Tier 2: Basic components (e.g. 折叠小刀, 和平手枪)
                    self._bag_synth_done_this_node = True
                    sw_on_board = "银狼lv999" in board_names

                    def _bag_item_tier(pair: tuple[int, str]) -> tuple[int, int]:
                        s_i, nm = pair
                        if nm in StrategyEngine.SILVERWOLF_EXCLUSIVES and sw_on_board:
                            return (0, s_i)
                        if nm and nm not in self.bundle.recipes.basic_items:
                            return (1, s_i)
                        return (2, s_i)

                    if known_bag:
                        best_slot, best_nm = min(known_bag, key=_bag_item_tier)
                        if best_slot in avail_equip_slots:
                            self._equip_slot_cursor = best_slot
                            slot_pt = (
                                self.bundle.layout.equipment_slots[self._equip_slot_cursor][0],
                                self.bundle.layout.equipment_slots[self._equip_slot_cursor][1],
                            )
                            cur_sig = compute_patch_signature(self._last_frame, slot_pt)
                            self._equip_slot_inspected = True
                            self._inspected_equip_sig = cur_sig
                            self._inspected_equip_name = best_nm
                            self._inspected_equip_locked = True

                # Click-to-inspect bag item EXACTLY ONCE before dragging (avoid border-highlight toggle loop!)
                if cur_sig is not None and not self._equip_slot_inspected:
                    self._equip_slot_inspected = True
                    self._inspected_equip_sig = cur_sig
                    self._inspected_equip_name = None
                    self._inspected_equip_locked = False
                    ix, iy = self.bundle.layout.point_to_px(slot_pt, snap.frame_width, snap.frame_height)
                    self.client.click(ix, iy, label=f"点击查看背包[{self._equip_slot_cursor}]装备详情")
                    return f"备战识装：点击查看背包[{self._equip_slot_cursor}]装备名称以匹配主方案/官方推荐"

                # Parse opened equipment tooltip HEADER ONLY (y=0.10..0.24, strictly ABOVE "可合成列表"!)
                # Skip overwriting when slot [0]'s name was already locked from multi-slot bag-synth scan.
                if not self._inspected_equip_locked:
                    header_texts = [
                        d.text
                        for d in snap.raw_texts
                        if 0.65 <= d.center_norm[0] <= 0.94 and 0.10 <= d.center_norm[1] <= 0.24
                    ]
                    parsed_item = StrategyEngine.extract_item_name_from_texts(header_texts)
                    if parsed_item:
                        self._inspected_equip_name = parsed_item
                item_name = self._inspected_equip_name
                bag_feat = (
                    extract_equip_icon_patch(self._last_frame, slot_pt)
                    if self._last_frame is not None
                    else None
                )

                is_basic_item = bool(item_name and item_name in self.bundle.recipes.basic_items)
                all_board = [
                    (
                        True,
                        s,
                        snap.frontline_unit_names.get(s),
                        snap.frontline_unit_costs.get(s, 1),
                        snap.frontline_item_counts.get(s, 0),
                    )
                    for s in snap.occupied_frontline_slots
                    if (True, s) not in self._rejected_equip_targets
                    and (snap.frontline_item_counts.get(s, 0) < 3 or is_basic_item)
                ] + [
                    (
                        False,
                        s,
                        snap.backline_unit_names.get(s),
                        snap.backline_unit_costs.get(s, 1),
                        snap.backline_item_counts.get(s, 0),
                    )
                    for s in snap.occupied_backline_slots
                    if (False, s) not in self._rejected_equip_targets
                    and (snap.backline_item_counts.get(s, 0) < 3 or is_basic_item)
                ]

                # On-demand live in-game Official Recommendation query (Priority #2 for heroes NOT in active team plan!):
                # First check if Priority #1 (active team plan unit_builds or Silver Wolf exclusive) ALREADY claims this item
                # for an open (<3) unit on board — if so, equip immediately without wasting clicks on support hero panels!
                claimed_by_main_plan = bool(
                    item_name
                    and (
                        item_name in StrategyEngine.SILVERWOLF_EXCLUSIVES
                        or any(
                            t[2]
                            and t[4] < 3
                            and item_name in self.team.equipment.unit_builds.get(t[2], [])
                            for t in all_board
                        )
                    )
                )
                if not claimed_by_main_plan and self._last_frame is not None and self._rec_query_target is None:
                    unqueried_hero: Optional[tuple[bool, int, Optional[str]]] = None
                    for _is_f, _s, _nm, _cost, _items in all_board:
                        if _items >= 3:
                            continue
                        if _nm and _nm in self.team.equipment.unit_builds:
                            continue
                        _skey = f"{'F' if _is_f else 'B'}{_s}"
                        if (_nm and _nm in self._official_rec_cache) or _skey in self._official_rec_cache:
                            continue
                        unqueried_hero = (_is_f, _s, _nm)
                        break
                    if unqueried_hero is not None:
                        _is_f, _s, _nm = unqueried_hero
                        self._rec_query_target = unqueried_hero
                        self._rec_query_attempts = 0
                        _coords = (
                            self.bundle.layout.frontline_slots
                            if _is_f
                            else (snap.active_backline_coords or self.bundle.layout.backline_slots)
                        )
                        _pt_norm = _coords[min(_s, len(_coords) - 1)]
                        # Save clean 64x64 slot portrait BEFORE opening detail panel so we can 1:1 auto-learn ANY new hero!
                        self._rec_query_patch = extract_slot_portrait(
                            self._last_frame, (_pt_norm[0], _pt_norm[1])
                        )
                        _hx, _hy = self.bundle.layout.point_to_px(
                            _pt_norm, snap.frame_width, snap.frame_height
                        )
                        _lbl = _nm or f"{'前台' if _is_f else '后台'}[{_s}]"
                        self.client.click(_hx, _hy, label=f"点击「{_lbl}」查询游戏内官方推荐装备")
                        return f"官方推荐采集：点击「{_lbl}」打开详情准备读取官方推荐装备"

                def _board_equip_score(t: tuple[bool, int, Optional[str], int, int]) -> float:
                    is_f, s_idx, u_nm, u_cost, u_items = t
                    s_key = f"{'F' if is_f else 'B'}{s_idx}"
                    rec_entry = (self._official_rec_cache.get(u_nm) if u_nm else None) or self._official_rec_cache.get(s_key)
                    rec_tier = None
                    if rec_entry is not None and bag_feat is not None:
                        rec_tier, _sim = match_equip_against_official_recs(bag_feat, rec_entry[0], rec_entry[1])
                    full_penalty = -900.0 if u_items >= 3 else 0.0
                    return (
                        self.strategy.unit_equip_priority(
                            u_nm, u_cost, item_name=item_name, official_rec_tier=rec_tier
                        )
                        + full_penalty
                        + (120.0 if (is_f and item_name is None and rec_tier is None) else 0.0)
                        - s_idx * 5.0
                    )

                # Rank by Priority #1 (Active Team Plan) -> Priority #2 (Live In-Game Official Recommend)!
                all_board.sort(key=_board_equip_score, reverse=True)
                # Detect Silver Wolf exclusive item:
                # Trust parsed tooltip name strictly when known (avoid false magenta hits on 反重力皮靴 etc.);
                # only fall back to bottom-right magenta badge pixels when item_name failed OCR.
                is_sw_exclusive = bool(item_name and item_name in StrategyEngine.SILVERWOLF_EXCLUSIVES)
                if not is_sw_exclusive and item_name is None and self._last_frame is not None:
                    h_f, w_f = self._last_frame.shape[:2]
                    ex_f, ey_f = slot_pt
                    br_patch = self._last_frame[
                        int((ey_f + 0.002) * h_f) : int((ey_f + 0.026) * h_f),
                        int((ex_f + 0.002) * w_f) : int((ex_f + 0.020) * w_f),
                    ]
                    if br_patch.size > 0:
                        hsv_br = cv2.cvtColor(br_patch, cv2.COLOR_BGR2HSV)
                        mag_ratio = float(
                            ((hsv_br[:, :, 0] >= 130) & (hsv_br[:, :, 0] <= 168) & (hsv_br[:, :, 1] >= 80) & (hsv_br[:, :, 2] >= 110)).mean()
                        )
                        is_sw_exclusive = mag_ratio >= 0.14

                if is_sw_exclusive:
                    # Exclusive Silver Wolf hack items ONLY belong on 银狼lv999 — if she is 3/3 full,
                    # wrench her AT MOST ONCE per run per exclusive item (avoid stripping/re-equipping every turn
                    # when she already holds 3 items and a surplus exclusive sits in the bag!).
                    sw_open = [t for t in all_board if t[2] == "银狼lv999" and t[4] < 3]
                    wrench_key = item_name or "__sw_exclusive_unknown__"
                    if not sw_open and wrench_key not in self._wrenched_sw_items_this_run:
                        for f_s in snap.occupied_frontline_slots:
                            if (
                                snap.frontline_unit_names.get(f_s) == "银狼lv999"
                                and snap.frontline_item_counts.get(f_s, 0) >= 3
                                and (True, f_s) not in self._wrenched_this_node
                            ):
                                self._wrenched_this_node.add((True, f_s))
                                self._wrenched_sw_items_this_run.add(wrench_key)
                                self._rejected_equip_targets.discard((True, f_s))
                                # Stripped items jump into bag[0..2] -> reset inspection state so we re-read them cleanly!
                                self._last_equip_sig = None
                                self._last_equip_target = None
                                self._equip_slot_inspected = False
                                self._inspected_equip_sig = None
                                self._inspected_equip_name = None
                                self._inspected_equip_locked = False
                                self._equip_slot_cursor = 0
                                self._equip_target_cursor = 0
                                self._skipped_equip_slots.clear()
                                self._bag_synth_names.clear()
                                self._bag_synth_cursor = None
                                self._bag_synth_done_this_node = False
                                self.actions.wrench_unit(snap, f_s, frontline=True)
                                return f"备战拆装：「银狼lv999」已满3件装，用免费扳手一键下装以腾出格子穿戴专属「{item_name or '骇客改件'}」"
                    all_board = sw_open
                elif cannot_equip_toast:
                    # Game explicitly said this item cannot be worn by that hero -> skip non-frontline targets!
                    all_board = [t for t in all_board if t[0]]
                if not all_board or self._equip_target_cursor >= 4:
                    # No valid owner accepted this item -> skip this bag slot for this node and move to next available!
                    self._skipped_equip_slots.add(self._equip_slot_cursor)
                    remaining_avail = [s for s in avail_equip_slots if s not in self._skipped_equip_slots]
                    self._equip_slot_cursor = remaining_avail[0] if remaining_avail else (self._equip_slot_cursor + 1)
                    self._equip_target_cursor = 0
                    self._last_equip_sig = None
                    self._last_equip_target = None
                    self._inspected_equip_sig = None
                    self._equip_slot_inspected = False
                    self._inspected_equip_name = None
                    self._inspected_equip_locked = False
                    self._rejected_equip_targets.clear()
                else:
                    is_front, carry_slot, c_name, _c_cost, _c_items = all_board[0]
                    self._equip_attempts_this_node += 1
                    self._last_equip_sig = cur_sig
                    self._last_equip_target = (is_front, carry_slot)
                    self._bag_synth_names.clear()
                    self._bag_synth_cursor = None
                    self.actions.drag_equipment_to_unit(
                        snap,
                        self._equip_slot_cursor,
                        carry_slot,
                        frontline=is_front,
                    )
                    zone_name = "前台" if is_front else "后台"
                    label = c_name or f"{zone_name}[{carry_slot}]"
                    item_tag = f"「{item_name}」" if item_name else ""
                    return f"备战穿装：依推荐出装将背包[{self._equip_slot_cursor}]{item_tag}拖给「{label}」"

            # 3c. Plane-3 Smart Consumable Usage (Duplicator / Projector -> accelerate 2★/3★ Main Carry!)
            if (
                not snap.shop_is_open
                and snap.plane >= 3
                and snap.occupied_consumable_slots
                and self._last_frame is not None
            ):
                if self._consumable_inspect_cursor is not None:
                    c_idx = self._consumable_inspect_cursor
                    self._consumable_inspect_cursor = None
                    self._consumable_checked_this_node.add(c_idx)
                    c_hdr = " ".join(
                        d.text
                        for d in snap.raw_texts
                        if 0.65 <= d.center_norm[0] <= 0.94 and 0.10 <= d.center_norm[1] <= 0.28
                    )
                    is_duplicator = any(k in c_hdr for k in ("投影仪", "复制器", "复制", "拷贝")) and (
                        "冶金炉" not in c_hdr and "重铸" not in c_hdr
                    )
                    if is_duplicator:
                        # Find highest-priority 3★ target or top-2 carry currently on board
                        dup_target: Optional[tuple[bool, int, str, int]] = None
                        prio_names = list(self.team.economy.three_star_targets) + list(self.team.carry_priority[:2])
                        for rank_i, want_nm in enumerate(prio_names):
                            for is_f, occ_s, nm_map in (
                                (True, snap.occupied_frontline_slots, snap.frontline_unit_names),
                                (False, snap.occupied_backline_slots, snap.backline_unit_names),
                            ):
                                for s_i in occ_s:
                                    if nm_map.get(s_i) == want_nm:
                                        dup_target = (is_f, s_i, want_nm, rank_i)
                                        break
                                if dup_target is not None:
                                    break
                            if dup_target is not None:
                                break
                        if dup_target is not None:
                            d_front, d_slot, d_name, _ = dup_target
                            self.actions.drag_consumable_to_unit(
                                snap, c_idx, d_slot, frontline=d_front, item_label="投影仪/复制器"
                            )
                            return f"备战消耗品：位面3使用「投影仪/复制器」[{c_idx}]复制主C「{d_name}」追星"
                    # Not a duplicator (e.g. 冶金炉) -> remember icon signature so we don't re-click it every round!
                    c_sig = self._extract_consumable_sig(self._last_frame, c_idx)
                    if c_sig is not None:
                        self._ignored_consumable_sigs[c_idx] = c_sig
                    self.actions.click_safe_blank(snap, label="关闭消耗品说明浮窗")
                    return f"备战消耗品：已识别消耗品[{c_idx}]({c_hdr[:12] or '非复制器'})，暂保留"

                uninspected_cons = []
                for c in snap.occupied_consumable_slots:
                    if c in self._consumable_checked_this_node:
                        continue
                    prev_sig = self._ignored_consumable_sigs.get(c)
                    if prev_sig is not None:
                        cur_csig = self._extract_consumable_sig(self._last_frame, c)
                        if cur_csig is not None and float(np.mean(np.abs(cur_csig.astype(float) - prev_sig.astype(float)))) < 6.0:
                            continue
                    uninspected_cons.append(c)
                if uninspected_cons:
                    c_idx = uninspected_cons[0]
                    self._consumable_inspect_cursor = c_idx
                    cx = (0.920, 0.880, 0.840)[min(c_idx, 2)]
                    px, py = self.bundle.layout.point_to_px([cx, 0.150], snap.frame_width, snap.frame_height)
                    self.client.click(px, py, label=f"查看消耗品[{c_idx}]类型")
                    return f"备战消耗品：位面3检查消耗品槽位[{c_idx}]是否为复制器/投影仪"

            # 4. PRIORITY #4: Open shop drawer to buy target cards / use free refreshes / manage interest & leveling
            if snap.shop_is_open:
                self._shop_checked_this_node = True
                self._open_shop_attempts_this_node = 0
            if not snap.shop_is_open and not self._shop_checked_this_node and "open_shop" in snap.action_buttons:
                self._shop_checked_this_node = True
                self._open_shop_attempts_this_node += 1
                self._force_dump_next_frame = True
                self.actions.open_shop(snap)
                return f"备战商店：展开商店查看本轮卡池 (Gold={snap.gold}, 免费刷新={snap.free_refreshes}, Lv={snap.level})"

            # Detect if the previous shop buy click failed (e.g. bench full or locked shop) so we never loop forever
            if self._last_buy_attempt is not None:
                prev_idx, prev_raw = self._last_buy_attempt
                if (
                    0 <= prev_idx < len(snap.shop_slots)
                    and snap.shop_slots[prev_idx].raw_text == prev_raw
                    and prev_raw
                ):
                    self._skipped_shop_slots.add(prev_idx)
                    logger.warning("商店槽位 [%d] 购买未生效（可能备战席满/金币不足/商店锁定），本轮跳过", prev_idx)
                self._last_buy_attempt = None

            # Detect if previous buy_exp clicks had zero effect (e.g. 控制规模 capped at 满级 Lv.7 but OCR missed 满级!)
            if self._last_levelup_check is not None:
                prev_g, prev_l, streak = self._last_levelup_check
                if (
                    prev_g is not None
                    and snap.gold is not None
                    and snap.gold >= prev_g
                    and snap.level == prev_l
                ):
                    streak += 1
                    if streak >= 2:
                        self._level_capped_this_run = True
                        snap.is_max_level = True
                        self._last_levelup_check = None
                        logger.info("检测到升级点击连续未消耗金币/未升级（已达本局等级上限 Lv.%s），自动停止升本转入刷牌", snap.level)
                    else:
                        self._last_levelup_check = (prev_g, prev_l, streak)
                else:
                    self._last_levelup_check = None

            # Detect if refresh_shop is disabled/locked (e.g. "禁止刷新" strategy/affix -> 2 clicks with identical shop!)
            if snap.shop_is_open and self._last_refresh_shop_sig is not None:
                cur_shop_sig = tuple(s.raw_text for s in snap.shop_slots)
                if cur_shop_sig == self._last_refresh_shop_sig and any(cur_shop_sig):
                    self._refresh_unchanged_streak += 1
                    if self._refresh_unchanged_streak >= 2:
                        self._refresh_locked_this_node = True
                        logger.info("检测到连续刷新商店卡面无变化（可能为禁止刷新/商店锁定），本节点跳过继续刷店")
                else:
                    self._refresh_unchanged_streak = 0
                self._last_refresh_shop_sig = None

            # Only restrict rolling when bench is truly 9/9 full with zero off-team cards left to sell!
            # At 8/9 there is still 1 open slot to buy Main Carries & trigger 2★/3★ merges!
            bench_tight = len(snap.occupied_bench_slots) >= 9 and not off_team_bench
            decision = self.strategy.plan_prep_turn(
                snap,
                refreshes_used_this_node=(99 if self._refresh_locked_this_node else self._refreshes_this_node),
                skipped_slots=self._skipped_shop_slots,
                bench_tight=bench_tight,
            )
            valid_buys = decision.buy_shop_indices
            if valid_buys:
                slot_idx = valid_buys[0]
                slot_raw = snap.shop_slots[slot_idx].raw_text if slot_idx < len(snap.shop_slots) else ""
                matched_name = snap.shop_slots[slot_idx].matched_unit if slot_idx < len(snap.shop_slots) else None
                self._last_buy_attempt = (slot_idx, slot_raw)
                self._just_bought_unit = True
                self._pending_buy_unit_name = matched_name
                self._bought_units_this_run += 1
                slot_cost = (
                    snap.shop_slots[slot_idx].cost
                    if slot_idx < len(snap.shop_slots) and snap.shop_slots[slot_idx].cost is not None
                    else 0
                )
                if self._last_gold is not None:
                    self._last_gold = max(0, self._last_gold - slot_cost)
                self.actions.buy_shop_slot(snap, slot_idx)
                return f"备战买牌：购买槽位 [{slot_idx}] {matched_name or slot_raw}"
            if decision.synthesis_pair is not None:
                sa, sb, name = decision.synthesis_pair
                self.actions.synthesize_equipment(snap, sa, sb, name)
                return f"备战合装：{decision.reason}"
            if decision.should_level_up:
                prev_streak = self._last_levelup_check[2] if self._last_levelup_check is not None else 0
                self._last_levelup_check = (snap.gold, snap.level, prev_streak)
                if self._last_gold is not None:
                    self._last_gold = max(0, self._last_gold - 4)
                self.actions.buy_exp(snap)
                return f"备战升级：{decision.reason}"
            if decision.should_refresh:
                if not snap.shop_is_open:
                    if self._shop_close_count_this_node >= 2 or self._open_shop_attempts_this_node >= 3:
                        self.actions.start_battle(snap)
                        return f"备战结束：商店无法展开或已完成检查，直接出战 ({decision.reason})"
                    if self._open_shop_attempts_this_node == 1:
                        # Dismiss any lingering equipment tooltip / overlay before retrying open_shop!
                        self.actions.click_safe_blank(snap, label="先点击空白关闭残留浮窗再展开商店")
                    self._open_shop_attempts_this_node += 1
                    self.actions.open_shop(snap)
                    return f"备战刷店：先展开商店准备刷新 ({decision.reason})"
                self._refreshes_this_node += 1
                self._last_refresh_shop_sig = tuple(s.raw_text for s in snap.shop_slots)
                if self._last_gold is not None:
                    roll_cost = 0 if snap.free_refreshes > 0 else 2
                    self._last_gold = max(0, self._last_gold - roll_cost)
                self._skipped_shop_slots.clear()
                self.actions.refresh_shop(snap)
                return f"备战刷店({self._refreshes_this_node})：{decision.reason}"
            if decision.ready_for_battle:
                if snap.shop_is_open:
                    self._shop_close_count_this_node += 1
                    self.actions.close_shop(snap)
                    return "备战结束：先收起商店检查布阵与穿装后再出战"
                self._start_battle_attempts_this_node += 1
                if self._start_battle_attempts_this_node == 2 and self._last_frame is not None:
                    # Save a one-shot PrintWindow diagnostic frame if start_battle is unexpectedly blocked!
                    dbg_path = self.bundle.root / "logs" / "debug" / "stuck_prep.png"
                    dbg_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(dbg_path), self._last_frame)
                if self._start_battle_attempts_this_node >= 3:
                    # A blocking modal (e.g. Trailblazer Shop / tooltip) is swallowing start_battle clicks -> dismiss via ESC!
                    self._start_battle_attempts_this_node = 0
                    self.client.press_key("ESC", label="出战连点未响应，按 ESC 关闭遮挡弹窗")
                    return "备战纠错：出战连续未响应，按 ESC 关闭遮挡弹窗后重试"
                self.actions.start_battle(snap)
                return f"备战结束：{decision.reason}"
            return "备战等待"

        if snap.state == ScreenState.BATTLE:
            if snap.auto_battle_active:
                self._battle_auto_confirmed_session = True
                self._battle_no_auto_streak = 0
                return "战斗进行中 (自动战斗=已开启)..."
            if self._battle_auto_confirmed_session:
                # HSR persists auto-battle ON across all nodes; never press V again during bright skill/ult flashes!
                return "战斗进行中 (自动战斗已锁定开启，等待技能/大招特效)..."
            self._battle_no_auto_streak += 1
            if (
                self.settings.battle.ensure_auto_battle
                and not self._auto_battle_sent_for_node
                and self._battle_no_auto_streak >= 6
            ):
                self.actions.ensure_auto_battle(self.settings.battle.auto_battle_hotkey)
                self._auto_battle_sent_for_node = True
                return "战斗中：开局连续6帧未见自动战斗开启，已触发 V 键"
            return "战斗进行中 (等待/大招动画)..."

        if snap.state == ScreenState.REWARD_DROP:
            if any(k in d.text for d in snap.raw_texts for k in ("重选主角光环", "提示：")):
                # Verified on crop_tutorial.png: glowing cyan spotlight box is top-left (115, 140) = (0.072, 0.155)!
                sx = int(round(0.072 * snap.frame_width))
                sy = int(round(0.155 * snap.frame_height))
                self.client.click(sx, sy, label="点击左上角教学高亮框解除遮罩")
                return "教学提示遮罩：点击左上角高亮框解除遮罩"
            if "confirm" in snap.action_buttons:
                self.actions.click_button(snap, "confirm", label="领取战利品")
            else:
                self.actions.click_safe_blank(snap, label="点击领取战利品")
            return "战利品弹窗：已领取"

        if snap.state == ScreenState.DIALOG_CONFIRM:
            if any(k in d.text for d in snap.raw_texts for k in ("主角光环与奇遇详情", "奇遇详情")):
                # Dismiss tutorial spotlight (if any) and close details overlay via top-right X + ESC
                self.actions.click_safe_blank(snap, label="消掉重选提示气泡")
                self.client.click(int(round(0.966 * snap.frame_width)), int(round(0.062 * snap.frame_height)), label="点击右上角X关闭光环详情")
                self.client.press_key("ESC", label="按ESC关闭光环详情")
                return "主角光环与奇遇详情：关闭详情页返回备战"
            if any(
                k in d.text
                for d in snap.raw_texts
                for k in ("开拓商店", "开拓银轨商店", "剩余开拓力")
            ):
                close_btn = next(
                    (
                        d
                        for d in snap.raw_texts
                        if d.text.strip() in ("关闭", "离开", "退出", "返回", "跳过")
                    ),
                    None,
                )
                if close_btn is not None:
                    self.client.click(*close_btn.center_px, label="点击关闭开拓商店")
                    return "开拓商店：点击关闭按钮返回备战"
                self.client.press_key("ESC", label="按 ESC 关闭开拓商店")
                return "开拓商店：按 ESC 关闭返回备战"
            if any(
                k in d.text
                for d in snap.raw_texts
                for k in ("攻略详情", "热门攻略", "前往攻略广场", "应用攻略", "复制攻略码")
            ):
                self.client.press_key("ESC", label="关闭游戏内攻略页返回备战")
                return "游戏内攻略页：按 ESC 返回备战/大厅"
            if any(k in d.text for d in snap.raw_texts for k in ("推荐装备", "次选装备", "推荐光环")) or (
                any("出售" in d.text for d in snap.raw_texts)
                and any(k in d.text for d in snap.raw_texts for k in ("详情", "推荐", "终结技", "战技", "天赋"))
            ):
                if self._rec_query_target is not None:
                    q_front, q_slot, q_name = self._rec_query_target
                    q_key = f"{'F' if q_front else 'B'}{q_slot}"
                    has_rec_panel = any(k in d.text for d in snap.raw_texts for k in ("推荐装备", "次选装备"))
                    if has_rec_panel and self._last_frame is not None:
                        p_feats, s_feats = extract_official_recommend_icons(self._last_frame)
                        # Also read hero name from top-right detail card header (x=0.75..0.88, y=0.18..0.24)
                        header_dets = [
                            d.text.strip()
                            for d in snap.raw_texts
                            if 0.75 <= d.center_norm[0] <= 0.88
                            and 0.17 <= d.center_norm[1] <= 0.24
                            and d.text.strip() not in ("试用", "前台", "后台", "日前台", "口后台", "辅助", "输出", "生存")
                            and not d.text.strip().isdigit()
                        ]
                        cache_keys = [q_key]
                        if q_name:
                            cache_keys.append(q_name)
                        live_roles = (
                            set(self.bundle.live_game_config.role_bonds.keys())
                            if self.bundle.live_game_config is not None
                            else set()
                        )
                        known_heroes = live_roles | set(self.team.all_known_units())
                        learned_name: Optional[str] = None
                        if header_dets:
                            raw_hdr_name = header_dets[0]
                            cand_name = canonicalize_unit_name(raw_hdr_name)
                            if cand_name not in known_heroes:
                                # Recover truncated OCR detail headers (e.g. "刃" -> "千冶·刃", "光" -> "爻光")
                                if q_name and q_name in known_heroes and (q_name.endswith(cand_name) or cand_name in q_name):
                                    cand_name = q_name
                                else:
                                    suffix_matches = [
                                        h
                                        for h in known_heroes
                                        if h.endswith(cand_name) or (len(cand_name) >= 2 and cand_name in h)
                                    ]
                                    if len(suffix_matches) == 1:
                                        cand_name = suffix_matches[0]
                            learned_name = cand_name
                            cache_keys.append(raw_hdr_name)
                            if learned_name != raw_hdr_name:
                                cache_keys.append(learned_name)
                            # Auto-learn 1:1 in-game portrait ONLY for real known heroes & backfill board slot identity!
                            if learned_name in known_heroes:
                                if q_front:
                                    self._confirmed_front_names[q_slot] = learned_name
                                else:
                                    self._confirmed_back_names[q_slot] = learned_name
                                if self._rec_query_patch is not None:
                                    self.portrait_bank.learn(learned_name, self._rec_query_patch)
                        self._official_rec_cache.put(cache_keys, p_feats, s_feats)
                        hero_lbl = learned_name or q_name or q_key
                        self._rec_query_target = None
                        self._rec_query_patch = None
                        self._rec_query_attempts = 0
                        self.actions.click_safe_blank(snap, label=f"采集完「{hero_lbl}」官方推荐，关闭浮窗")
                        return f"官方推荐采集完成：已读取「{hero_lbl}」推荐装备({len(p_feats)})与次选装备({len(s_feats)})（已写入本局临时缓存）"
                    rec_btn = next(
                        (
                            d
                            for d in snap.raw_texts
                            if d.text.strip() == "推荐"
                            and 0.72 <= d.center_norm[0] <= 0.86
                            and 0.70 <= d.center_norm[1] <= 0.80
                        ),
                        None,
                    )
                    if rec_btn is not None and self._rec_query_attempts < 2:
                        self._rec_query_attempts += 1
                        self.client.click(*rec_btn.center_px, label="点击「推荐」展开官方推荐装备")
                        return "官方推荐采集：点击「推荐」按钮展开该角色官方推荐装备"
                    # Fallback: cache empty so we don't loop on this hero
                    fallback_keys = [q_key] + ([q_name] if q_name else [])
                    self._official_rec_cache.put(fallback_keys, [], [])
                    self._rec_query_target = None
                    self._rec_query_attempts = 0
                self.actions.click_safe_blank(snap, label="关闭角色详情/推荐出装浮窗")
                return "角色详情/推荐浮窗：点击空白关闭返回备战"
            if any(k in d.text for d in snap.raw_texts for k in ("位面详情", "敌方信息", "是否中断挑战", "放弃并结算")) or (
                any("角色详情" in d.text for d in snap.raw_texts) and any("购买" in d.text for d in snap.raw_texts)
            ):
                self.client.press_key("ESC", label="关闭信息/商店角色预览/退出弹窗")
                return "信息/商店预览弹窗：按 ESC 安全返回"
            self.actions.click_button(snap, "confirm", "confirm_choice_btn", label="通用弹窗确认")
            return "确认弹窗：已点击确认"

        if snap.state == ScreenState.SETTLEMENT:
            if not self._settlement_recorded_for_run:
                self._record_settlement(snap)
                self._settlement_recorded_for_run = True
            # Step 1: advance multi-page settlement summary (e.g. "下一页" / "确认")
            if "confirm" in snap.action_buttons:
                self.actions.click_button(snap, "confirm", label="结算翻页/确认")
                return f"对局结算中（累计 {self.stats.runs_completed} 局）：点击下一页/确认"
            # Step 2: if restarting or finishing, click restart/back_lobby (or blank click for transition banner)
            want_more_runs = self.settings.runtime.auto_restart_loop and (
                self.settings.runtime.max_runs == 0 or self.stats.runs_completed < self.settings.runtime.max_runs
            )
            if want_more_runs and "restart" in snap.action_buttons:
                self._reset_run_state()
                self.actions.click_button(snap, "restart", label="结算再次挑战")
                return f"对局结算完成（累计 {self.stats.runs_completed} 局），已清理本局临时缓存并点击再次挑战"
            if "back_lobby" in snap.action_buttons:
                self._reset_run_state()
                self.actions.click_button(snap, "back_lobby", label="结算退出返回大厅")
                if not want_more_runs:
                    self.stop()
                    return f"对局结算完成（累计 {self.stats.runs_completed} 局），已清理本局临时缓存并达到目标局数停止"
                return f"对局结算完成（累计 {self.stats.runs_completed} 局），已清理本局临时缓存并返回大厅准备下一局"
            self.actions.click_safe_blank(snap, label="推进结算动画")
            return f"对局结算中（累计 {self.stats.runs_completed} 局）：点击空白继续"

        # UNKNOWN state stall recovery (check local AI-learned rules -> DeepSeek Flash AI -> blank click fallback)
        elapsed = now - self._last_state_change_ts
        if elapsed >= self.settings.ai_fallback.stall_seconds and self._last_frame is not None:
            ai_msg = self._try_ai_recovery(
                self._last_frame,
                snap,
                stall_reason=f"未知画面(UNKNOWN)停留超 {int(elapsed)}s",
            )
            if ai_msg is not None:
                return ai_msg
        if elapsed >= self.settings.runtime.stall_timeout_sec:
            self._last_state_change_ts = now
            self._ai_calls_this_stall = 0
            self.actions.click_safe_blank(snap, label="未知画面超时兜底点击")
            return f"未知画面停留超 {int(elapsed)}s，执行安全空白点击尝试推进"
        return "识别中 / 过场动画..."

    def _detect_periodic_action_cycle(self) -> Optional[str]:
        """
        Detect multi-step periodic action loops (period P=1..5 repeated >= 3 full cycles)
        where core game progress (gold, level, exp, pop, bench count, equip count) did NOT change —
        catches loops like 'inspect[0] -> inspect[1] -> inspect[2] -> synthesize' even when tooltips
        make frame-to-frame pixel diffs > 5!
        """
        hist = list(self._recent_action_keys)
        n = len(hist)
        for p in range(1, 6):
            need = p * 3
            if n < need:
                continue
            window = hist[-need:]
            acts = [item[0] for item in window]
            progs = [item[1] for item in window]
            # Must have identical progress snapshot across all 3 cycles (no gold/exp/pop/bench/equip change)
            if len(set(progs)) != 1:
                continue
            # Check exact 3x repetition of the p-step action sequence
            if acts[:p] == acts[p : 2 * p] == acts[2 * p :]:
                sample = " → ".join(a.split(":", 1)[-1][:16] for a in acts[:p])
                return f"检测到 {p} 步周期死循环连续重复 3 轮且状态无进展（{sample}）"
        return None

    def _execute_screen_rule(self, snap: GameSnapshot, rule: ScreenRule) -> str:
        """Execute a unified hot-reloaded rule from `config/screen_rules.json` (built-in or AI-learned)."""
        tag = f"统一规则({rule.id})" if rule.source == "builtin" else f"热更新AI规则({rule.id})"
        self.rule_engine.mark_rule_executed(rule, self._last_frame, snap)

        if rule.action == "click_text" and rule.click_text:
            target_det = next(
                (
                    d
                    for d in snap.raw_texts
                    if rule.click_text in d.text.strip() and len(d.text.strip()) <= max(4, len(rule.click_text) + 2)
                ),
                None,
            )
            if target_det is not None:
                self.client.click(*target_det.center_px, label=f"{tag} 点击「{target_det.text.strip()}」")
                return f"[{tag}] 点击「{target_det.text.strip()}」：{rule.reason}"
            if rule.key:
                self.client.press_key(rule.key, label=rule.reason or f"{tag} 按键 {rule.key}")
                return f"[{tag}] {rule.reason or f'按键 {rule.key}'}"
        if rule.action == "press_key" and rule.key:
            self.client.press_key(rule.key, label=rule.reason or f"{tag} 按键 {rule.key}")
            return f"[{tag}] {rule.reason or f'按键 {rule.key}'}"
        if rule.action == "click" and rule.x is not None and rule.y is not None:
            px, py = self.bundle.layout.point_to_px([rule.x, rule.y], snap.frame_width, snap.frame_height)
            self.client.click(px, py, label=rule.reason or f"{tag} 点击 ({px}, {py})")
            return f"[{tag}] {rule.reason or f'点击 ({px}, {py})'}"
        if rule.action == "click_blank":
            self.actions.click_safe_blank(snap, label=rule.reason or f"{tag} 点击空白")
            return f"[{tag}] {rule.reason or '点击空白继续'}"
        if (
            rule.action == "drag"
            and rule.x is not None
            and rule.y is not None
            and rule.x2 is not None
            and rule.y2 is not None
        ):
            p1 = self.bundle.layout.point_to_px([rule.x, rule.y], snap.frame_width, snap.frame_height)
            p2 = self.bundle.layout.point_to_px([rule.x2, rule.y2], snap.frame_width, snap.frame_height)
            self.client.drag(p1, p2, label=rule.reason or f"{tag} 拖拽 {p1}->{p2}")
            return f"[{tag}] {rule.reason or f'拖拽 {p1}->{p2}'}"
        self.actions.click_safe_blank(snap, label=f"{tag} 兜底空白点击")
        return f"[{tag}] {rule.reason or '已执行'}"

    def _try_ai_recovery(
        self,
        frame_bgr: np.ndarray,
        snap: GameSnapshot,
        stall_reason: str,
    ) -> Optional[str]:
        """Try locally verified AI-learned rules first (0ms, free), then live VLM fallback (DeepSeek Flash)."""
        # 1. Zero-cost locally learned rule match
        learned = self.ai_advisor.match_learned_rule(snap)
        if learned is not None:
            return self._execute_ai_decision(snap, learned)

        # 2. Live VLM call when enabled, cooled down, and under per-stall cap
        if (
            not self.ai_advisor.is_ready
            or not self.ai_advisor.cooldown_ready()
            or self._ai_calls_this_stall >= max(1, self.settings.ai_fallback.max_calls_per_stall)
        ):
            return None

        self._ai_calls_this_stall += 1
        team_summary = f"{self.team.name} | 主C={','.join(self.team.carry_priority[:2])}"
        decision = self.ai_advisor.advise(
            frame_bgr=frame_bgr,
            snap=snap,
            recent_actions=list(self._recent_actions),
            team_summary=team_summary,
            stall_reason=stall_reason,
        )
        if decision is None:
            return None
        return self._execute_ai_decision(snap, decision)

    def _execute_ai_decision(self, snap: GameSnapshot, decision: AIActionDecision) -> str:
        tag = "本地AI经验规则" if decision.source == "learned_rule" else f"AI托底({self.settings.ai_fallback.model})"
        if decision.action == "wait":
            return f"[{tag}] 研判继续等待：{decision.reason or '动画/过场进行中'}"
        if decision.action == "press_key" and decision.key:
            self.client.press_key(decision.key, label=f"{tag} 按键 {decision.key}")
            return f"[{tag}] 按键 {decision.key}：{decision.reason}"
        if decision.action == "click" and decision.x is not None and decision.y is not None:
            px, py = self.bundle.layout.point_to_px([decision.x, decision.y], snap.frame_width, snap.frame_height)
            self.client.click(px, py, label=f"{tag} 点击 ({px}, {py})")
            return f"[{tag}] 点击 ({px}, {py})：{decision.reason}"
        if (
            decision.action == "drag"
            and decision.x is not None
            and decision.y is not None
            and decision.x2 is not None
            and decision.y2 is not None
        ):
            p1 = self.bundle.layout.point_to_px([decision.x, decision.y], snap.frame_width, snap.frame_height)
            p2 = self.bundle.layout.point_to_px([decision.x2, decision.y2], snap.frame_width, snap.frame_height)
            self.client.drag(p1, p2, label=f"{tag} 拖拽 {p1}->{p2}")
            return f"[{tag}] 拖拽 {p1}->{p2}：{decision.reason}"
        return f"[{tag}] 跳过无效动作"

    def _find_best_board_upgrade(
        self,
        snap: GameSnapshot,
        board_names: set[str],
        only_front: bool = False,
    ) -> Optional[tuple[bool, int, int, str, str]]:
        """
        Find the highest-impact upgrade swap (bench_unit -> weaker board_unit) across BOTH frontline and backline.
        Main Carries (carry_priority[0..2]) ALWAYS take priority over raw high-cost non-carry units!
        """
        best_gain = 0.0
        best_plan: Optional[tuple[bool, int, int, str, str]] = None
        official_pos = (
            self.bundle.live_game_config.role_positions
            if self.bundle.live_game_config is not None
            else {}
        )

        zone_configs = [
            (
                True,
                "front",
                ("front", "both"),
                snap.occupied_frontline_slots,
                snap.frontline_unit_names,
                snap.frontline_unit_costs,
            ),
            (
                False,
                "back",
                ("back", "both"),
                snap.occupied_backline_slots,
                snap.backline_unit_names,
                snap.backline_unit_costs,
            ),
        ]
        if only_front:
            zone_configs = [zone_configs[0]]

        top_carry = self.team.carry_priority[0] if self.team.carry_priority else None
        for is_front, zone_key, allowed_roles, occ_board, b_names, b_costs in zone_configs:
            if not occ_board:
                continue
            sorted_board = sorted(
                occ_board,
                key=lambda idx: self.strategy.unit_board_value(
                    b_names.get(idx),
                    b_costs.get(idx, 1),
                    zone=zone_key,
                ),
            )

            for b_idx in snap.occupied_bench_slots:
                if b_idx in self._failed_deploy_bench or b_idx in self._tried_swap_bench:
                    continue
                cand_name = snap.bench_unit_names.get(b_idx)
                cand_phys = (
                    official_pos.get(cand_name)
                    if (cand_name and cand_name in official_pos)
                    else snap.bench_unit_roles.get(b_idx, "both")
                )
                front_has_room_now = len(snap.occupied_frontline_slots) < len(self.bundle.layout.frontline_slots)
                plan_slot = self.strategy.plan_slot_for_unit(
                    cand_name,
                    snap=snap,
                    physical_role=cand_phys,
                    front_has_room=front_has_room_now or (is_front and len(snap.occupied_frontline_slots) <= 2),
                )
                role = plan_slot[0] if plan_slot is not None else cand_phys
                if role not in allowed_roles:
                    continue
                if cand_name and (
                    cand_name in board_names
                    or any(bn and (cand_name.endswith(bn) or bn.endswith(cand_name)) for bn in board_names)
                ):
                    continue

                # Pick the weakest ELIGIBLE board slot (skip locked mascot slots like Peppy & protect front[0] carries!)
                front0_name = b_names.get(0)
                protect_front0 = is_front and (
                    front0_name is None or front0_name in self.team.carry_priority[:2]
                )
                target_slot: Optional[int] = None
                for slot_cand in sorted_board:
                    if (is_front, slot_cand) in self._locked_board_slots:
                        continue
                    if is_front and slot_cand == 0 and protect_front0 and cand_name != top_carry:
                        continue
                    target_slot = slot_cand
                    break
                if target_slot is None:
                    continue

                weakest_idx = target_slot
                weak_name = b_names.get(weakest_idx)
                weak_val = self.strategy.unit_board_value(
                    weak_name,
                    b_costs.get(weakest_idx, 1),
                    zone=zone_key,
                )

                # Protect unrecognized 4/5-cost board units ONLY against non-carry candidates (Main Carries always win!)
                if weak_name is None and b_costs.get(weakest_idx, 1) >= 4 and cand_name not in self.team.carry_priority[:3]:
                    continue
                # Never swap a bench copy onto the SAME hero already on board (even if portrait name was uncertain)
                # and never downgrade a 2★/3★ board unit with a lower-star bench unit (unless candidate is top-2 Main Carry!)
                if self._last_frame is not None:
                    b_coords = (
                        self.bundle.layout.frontline_slots
                        if is_front
                        else (snap.active_backline_coords or self.bundle.layout.backline_slots)
                    )
                    if weakest_idx < len(b_coords) and b_idx < len(self.bundle.layout.bench_slots):
                        from cw_auto.portrait_bank import detect_card_star_tier

                        board_pt = (b_coords[weakest_idx][0], b_coords[weakest_idx][1])
                        bench_pt = (self.bundle.layout.bench_slots[b_idx][0], self.bundle.layout.bench_slots[b_idx][1])
                        p_board = extract_slot_portrait(self._last_frame, board_pt)
                        p_bench = extract_slot_portrait(self._last_frame, bench_pt)
                        if p_board is not None and p_bench is not None:
                            direct_sim = PortraitBank._similarity(
                                p_bench,
                                PortraitBank._hs_hist(p_bench),
                                p_board,
                                PortraitBank._hs_hist(p_board),
                            )
                            if direct_sim >= 0.68:
                                continue

                        board_star = detect_card_star_tier(self._last_frame, board_pt)
                        bench_star = snap.bench_unit_stars.get(b_idx, 1)
                        weak_is_team = self.strategy.is_target_unit(weak_name)
                        late_units = set(self.team.phases["late"].all_units)
                        if board_star >= 2 and bench_star < board_star:
                            if weak_is_team and cand_name not in self.team.carry_priority[:2]:
                                # Always protect 2★/3★ in-team heroes against lower-star swaps (except top-2 carries)
                                continue
                            if not weak_is_team:
                                # Plane 1: keep 2★ off-team frontliners for HP stability (only top-2 carries replace);
                                # Plane 2+: allow any late-plan hero or top-2 carry to replace 2★ off-team fillers!
                                if snap.plane <= 1 and cand_name not in self.team.carry_priority[:2]:
                                    continue
                                if snap.plane >= 2 and cand_name not in late_units and cand_name not in self.team.carry_priority[:2]:
                                    continue
                cand_cost = snap.bench_unit_costs.get(b_idx, 1)
                cand_val = self.strategy.unit_board_value(cand_name, cand_cost, zone=zone_key)
                if b_idx in self._core_bench_slots and not cand_name:
                    # Newly bought core whose portrait wasn't yet matched still beats unknown early starters
                    cand_val += 200.0
                gain = cand_val - weak_val
                min_gain = (
                    80.0
                    if cand_name in self.team.carry_priority[:2]
                    else (120.0 if cand_name in self.team.carry_priority[:4] else 140.0)
                )
                if gain >= min_gain and gain > best_gain:
                    best_gain = gain
                    best_plan = (
                        is_front,
                        b_idx,
                        weakest_idx,
                        cand_name or f"席[{b_idx}]({cand_cost}费)",
                        weak_name or f"打工牌({b_costs.get(weakest_idx, 1)}费)",
                    )
        return best_plan

    def _find_cross_zone_upgrade(
        self,
        snap: GameSnapshot,
        board_names: set[str],
    ) -> Optional[tuple[str, bool, int, int, str, str]]:
        """
        Cross-zone upgrade when board is at population cap and same-zone swaps found nothing:
          - Case A ('direct_swap'): A physically 'both' in-team hero (e.g. 千冶·刃) sits on bench while an
            off-team filler (e.g. 1★ 波提欧/流萤) occupies frontline -> swap directly onto the off-team filler!
          - Case B ('bench_filler'): An in-team hero (e.g. backline 爻光/真珠 or frontline 花火) sits on bench
            while an off-team filler occupies the opposite zone AND the target zone has an empty slot AND bench
            has >=1 open slot (and removing a frontline filler keeps >=2 frontliners) -> drag the filler down
            to bench so the very next tick deploys the in-team hero into its exact 1-to-1 slot!
        Returns (action, is_filler_front, filler_board_idx, bench_idx, bench_label, filler_label).
        """
        official_pos = (
            self.bundle.live_game_config.role_positions
            if self.bundle.live_game_config is not None
            else {}
        )
        late_units = set(self.team.phases["late"].all_units)

        # Gather eligible in-team bench heroes not already on board
        bench_team_cands: list[tuple[float, int, str, str]] = []
        for b_idx in snap.occupied_bench_slots:
            if b_idx in self._failed_deploy_bench or b_idx in self._tried_swap_bench:
                continue
            c_nm = snap.bench_unit_names.get(b_idx)
            if not c_nm or not self.strategy.is_target_unit(c_nm):
                continue
            if c_nm in board_names or any(bn and (c_nm.endswith(bn) or bn.endswith(c_nm)) for bn in board_names):
                continue
            c_phys = official_pos.get(c_nm) or snap.bench_unit_roles.get(b_idx, "both")
            c_val = self.strategy.unit_board_value(c_nm, snap.bench_unit_costs.get(b_idx, 1))
            bench_team_cands.append((c_val, b_idx, c_nm, c_phys))
        if not bench_team_cands:
            return None
        bench_team_cands.sort(key=lambda x: x[0], reverse=True)

        # Helper: find weakest off-team filler in a given zone respecting Plane-1 2★ protection
        def _weakest_off_team(is_front: bool, bench_nm: str, bench_star: int) -> Optional[tuple[int, str]]:
            occ = snap.occupied_frontline_slots if is_front else snap.occupied_backline_slots
            names = snap.frontline_unit_names if is_front else snap.backline_unit_names
            costs = snap.frontline_unit_costs if is_front else snap.backline_unit_costs
            coords = (
                self.bundle.layout.frontline_slots
                if is_front
                else (snap.active_backline_coords or self.bundle.layout.backline_slots)
            )
            fillers: list[tuple[int, int, str]] = []
            for idx in occ:
                if (is_front, idx) in self._locked_board_slots:
                    continue
                w_nm = names.get(idx)
                # Require recognized off-team unit (never kick unrecognized Protagonist or 4/5-cost unknown)
                if not w_nm or self.strategy.is_target_unit(w_nm):
                    continue
                if is_front and idx == 0 and w_nm in self.team.carry_priority[:2]:
                    continue
                if self._last_frame is not None and idx < len(coords):
                    from cw_auto.portrait_bank import detect_card_star_tier

                    b_star = detect_card_star_tier(self._last_frame, (coords[idx][0], coords[idx][1]))
                    if b_star >= 2 and bench_star < b_star:
                        if snap.plane <= 1 and bench_nm not in self.team.carry_priority[:2]:
                            continue
                        if snap.plane >= 2 and bench_nm not in late_units and bench_nm not in self.team.carry_priority[:2]:
                            continue
                fillers.append((costs.get(idx, 1), idx, w_nm))
            if not fillers:
                return None
            fillers.sort(key=lambda x: (x[0], -x[1]))
            return (fillers[0][1], fillers[0][2])

        empty_front = [
            i for i in range(len(self.bundle.layout.frontline_slots)) if i not in snap.occupied_frontline_slots
        ]
        back_slot_count = len(snap.active_backline_coords or self.bundle.layout.backline_slots)
        empty_back = [i for i in range(back_slot_count) if i not in snap.occupied_backline_slots]
        has_empty_bench = len(snap.occupied_bench_slots) < len(self.bundle.layout.bench_slots)

        for _val, b_idx, c_nm, c_phys in bench_team_cands:
            b_star = snap.bench_unit_stars.get(b_idx, 1)
            # Case A: Physically 'both' team hero (e.g. 千冶·刃) directly replaces an off-team frontline filler!
            if c_phys == "both":
                f_filler = _weakest_off_team(True, c_nm, b_star)
                if f_filler is not None:
                    return ("direct_swap", True, f_filler[0], b_idx, c_nm, f_filler[1])
            # Case B1: Backline team hero (e.g. 爻光/真珠) + empty backline slot + frontline has >=3 units with off-team filler
            if c_phys in ("back", "both") and empty_back and has_empty_bench and len(snap.occupied_frontline_slots) >= 3:
                f_filler = _weakest_off_team(True, c_nm, b_star)
                if f_filler is not None:
                    return ("bench_filler", True, f_filler[0], b_idx, c_nm, f_filler[1])
            # Case B2: Frontline team hero + empty frontline slot + backline has off-team filler
            if c_phys in ("front", "both") and empty_front and has_empty_bench:
                b_filler = _weakest_off_team(False, c_nm, b_star)
                if b_filler is not None:
                    return ("bench_filler", False, b_filler[0], b_idx, c_nm, b_filler[1])
        return None

    @staticmethod
    def _extract_consumable_sig(frame: Optional[np.ndarray], slot_idx: int) -> Optional[np.ndarray]:
        """Extract a compact 20x20 BGR signature of a top-right consumable icon (冶金炉/投影仪/复制器)."""
        if frame is None:
            return None
        h, w = frame.shape[:2]
        cx = (0.920, 0.880, 0.840)[min(max(slot_idx, 0), 2)]
        px, py = int(round(cx * w)), int(round(0.150 * h))
        patch = frame[max(0, py - 10) : min(h, py + 10), max(0, px - 10) : min(w, px + 10)]
        return patch.copy() if patch.size > 0 else None

    def _find_filler_to_wrench_for_carry(
        self,
        snap: GameSnapshot,
    ) -> Optional[tuple[bool, int, str]]:
        """
        If an off-team filler on board holds equipment while a high-priority Main Carry on board has <3 items,
        return (is_front, filler_slot, carry_label) so we strip the filler with the free infinite wrench.
        """
        best_carry: Optional[tuple[float, str]] = None
        filler_with_items: Optional[tuple[bool, int]] = None

        for is_front, occ, names, costs, items in (
            (
                True,
                snap.occupied_frontline_slots,
                snap.frontline_unit_names,
                snap.frontline_unit_costs,
                snap.frontline_item_counts,
            ),
            (
                False,
                snap.occupied_backline_slots,
                snap.backline_unit_names,
                snap.backline_unit_costs,
                snap.backline_item_counts,
            ),
        ):
            for idx in occ:
                u_name = names.get(idx)
                u_cost = costs.get(idx, 1)
                u_items = items.get(idx, 0)
                prio = self.strategy.unit_equip_priority(u_name, u_cost)
                if prio >= 700.0 and u_items < 3:
                    if best_carry is None or prio > best_carry[0]:
                        best_carry = (prio, u_name or f"主C[{idx}]")
                elif (
                    prio < 200.0
                    and u_cost <= 2
                    and not (is_front and idx == 0)
                    and u_items >= 1
                    and (is_front, idx) not in self._wrenched_this_node
                    and (is_front, idx) not in self._locked_board_slots
                ):
                    if filler_with_items is None:
                        filler_with_items = (is_front, idx)

        if best_carry is not None and filler_with_items is not None:
            return (filler_with_items[0], filler_with_items[1], best_carry[1])
        return None

    def _reset_run_state(self) -> None:
        """Reset all per-match runtime state and clear per-run temp cache cleanly between continuous runs."""
        self.strategy.reset_run()
        self._core_bench_slots.clear()
        self._starter_board_slots = [3, 2, 1]
        self._last_node_key = ""
        self._last_plane = 0
        self._last_level = None
        self._last_gold = None
        self._level_capped_this_run = False
        self._last_levelup_check = None
        self._locked_board_slots.clear()
        self._unsellable_bench_slots.clear()
        self._last_sell_check = None
        self._refresh_locked_this_node = False
        self._last_refresh_shop_sig = None
        self._refresh_unchanged_streak = 0
        self._stall_static_ticks = 0
        self._ai_calls_this_stall = 0
        self._last_wrench_check = None
        self._last_swap_check = None
        self._low_hp_streak = 0
        self._shop_close_count_this_node = 0
        self._confirmed_front_names.clear()
        self._confirmed_back_names.clear()
        self._confirmed_bench_names.clear()
        self._last_board_front_names.clear()
        self._last_board_front_costs.clear()
        self._bag_synth_names.clear()
        self._bag_synth_cursor = None
        self._bag_synth_done_this_node = False
        self._bag_synth_attempts_this_node = 0
        self._failed_synth_pairs.clear()
        self._recent_action_keys.clear()
        self._stall_prev_progress = None
        self._consumable_checked_this_node.clear()
        self._consumable_inspect_cursor = None
        self._ignored_consumable_sigs.clear()
        self._official_rec_cache.clear()
        self._rec_query_target = None
        self._rec_query_patch = None
        self._rec_query_attempts = 0
        self._wrenched_sw_items_this_run.clear()
        self._skipped_equip_slots.clear()
        self._settlement_recorded_for_run = False
        self.stats.last_hp = None

    def _record_settlement(self, snap: GameSnapshot) -> None:
        self.stats.runs_completed += 1
        joined = " ".join(d.text for d in snap.raw_texts)
        if "失败" in joined:
            self.stats.runs_failed += 1
            return
        hp = snap.hp if snap.hp is not None else self.stats.last_hp
        if hp is None:
            return
        if hp >= self.settings.a8_rank_rules.target_hp_for_plus3:
            self.stats.runs_plus3 += 1
        elif hp >= 40:
            self.stats.runs_plus2 += 1
        else:
            self.stats.runs_plus1 += 1

    def run_forever(self, max_seconds: Optional[float] = None) -> None:
        """Run the FSM loop until stopped via F8, max_runs completion, or max_seconds timeout."""
        from cw_auto.win32_client import is_admin

        self.safety.start()
        start_ts = time.monotonic()
        if not self.client.dry_run and not is_admin():
            logger.warning(
                "⚠ 当前程序未以【管理员身份】运行！《崩坏：星穹铁道》默认以管理员权限运行，"
                "Windows 会拦截普通权限进程的模拟点击。若游戏无响应，请以管理员身份重启本程序！"
            )
        logger.info(
            "启动「货币战争·入画奇航」全自动托管 | 队伍=%s | 模式=%s | DryRun=%s | 停止=%s | 暂停=%s",
            self.team.name,
            self.settings.runtime.mode,
            self.client.dry_run,
            self.settings.safety.emergency_stop_hotkey,
            self.settings.safety.pause_toggle_hotkey,
        )
        try:
            while not self.safety.stop_event.is_set():
                if max_seconds is not None and (time.monotonic() - start_ts) >= max_seconds:
                    logger.info("已达到设定测试时长 %.1fs，自动停止。", max_seconds)
                    break
                if self.safety.paused:
                    time.sleep(0.25)
                    continue
                try:
                    snap, msg = self.step_once()
                    logger.info("[%s | %s] %s", snap.state.value, snap.stage_text or "-", msg)
                    interval = (
                        self.settings.battle.battle_poll_interval_sec
                        if snap.state == ScreenState.BATTLE
                        else self.settings.runtime.loop_interval_sec
                    )
                except RuntimeError as exc:
                    logger.warning("%s", exc)
                    interval = 2.0
                except Exception as exc:
                    logger.exception("主循环异常: %s", exc)
                    interval = 2.0
                time.sleep(interval)
        finally:
            self.safety.shutdown()
            logger.info("托管程序已安全退出。")


Tuple_StepResult = tuple[GameSnapshot, str]
