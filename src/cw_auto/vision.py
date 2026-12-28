from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from cw_auto.models import (
    ChoiceCardInfo,
    EquipmentRecipeBook,
    GameSnapshot,
    LayoutConfig,
    ScreenState,
    ShopSlotInfo,
    TeamConfig,
    TextDetection,
)
from cw_auto.ocr_engine import OcrEngine, normalize_zh
from cw_auto.portrait_bank import (
    PortraitBank,
    detect_card_cost_tier,
    detect_card_star_tier,
    detect_unit_item_count,
    extract_slot_portrait,
)

logger = logging.getLogger(__name__)

_STAGE_RE = re.compile(r"([1-3])\s*[-－—]\s*([1-9])")
_HP_PAIR_RE = re.compile(r"(\d{1,3})\s*/\s*(\d{2,3})")
_INT_RE = re.compile(r"\d+")
_POP_RE = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")
_LVL_RE = re.compile(r"(?:lv\.?|等级)\s*(\d{1,2})", re.IGNORECASE)
_HALO_REFRESH_RE = re.compile(r"刷新还剩\s*(\d+)\s*次")


class VisionAnalyzer:
    """Converts a 1600x900 (or 16:9 scaled) game frame into a structured GameSnapshot."""

    def __init__(
        self,
        ocr: OcrEngine,
        layout: LayoutConfig,
        team: TeamConfig,
        recipes: EquipmentRecipeBook,
        portrait_bank: Optional[PortraitBank] = None,
    ) -> None:
        self.ocr = ocr
        self.layout = layout
        self.team = team
        self.recipes = recipes
        self.portrait_bank = portrait_bank or PortraitBank()
        self._unit_lookup = self._build_unit_lookup(team)

    @staticmethod
    def _build_unit_lookup(team: TeamConfig) -> List[Tuple[str, str]]:
        """Return list of (normalized_alias, canonical_unit_name) sorted longest first."""
        pairs: List[Tuple[str, str]] = []
        for unit in team.all_known_units():
            pairs.append((normalize_zh(unit), unit))
        for canonical, aliases in team.unit_aliases.items():
            pairs.append((normalize_zh(canonical), canonical))
            for alias in aliases:
                pairs.append((normalize_zh(alias), canonical))
        # Deduplicate & sort longer aliases first to avoid partial collisions
        dedup = {}
        for k, v in pairs:
            if k:
                dedup[k] = v
        return sorted(dedup.items(), key=lambda kv: len(kv[0]), reverse=True)

    def match_unit_name(self, text: str) -> Optional[str]:
        if "武装箱" in text or "星徽" in text:
            return None
        norm = normalize_zh(text)
        if not norm:
            return None
        for alias_norm, canonical in self._unit_lookup:
            if alias_norm in norm:
                return canonical
        return None

    def analyze(self, frame_bgr: np.ndarray) -> GameSnapshot:
        h, w = frame_bgr.shape[:2]
        detections = self.ocr.detect(frame_bgr)
        return self.analyze_from_detections(frame_bgr, detections)

    def analyze_from_detections(
        self,
        frame_bgr: np.ndarray,
        detections: List[TextDetection],
    ) -> GameSnapshot:
        h, w = frame_bgr.shape[:2]
        snap = GameSnapshot(frame_width=w, frame_height=h, raw_texts=detections)
        snap.action_buttons = self._extract_action_buttons(detections)
        snap.state = self._classify_state(detections, frame_bgr)

        # Parse stage, HP, gold, level/pop whenever present
        self._parse_stage(snap, detections)
        self._parse_hp(snap, detections)
        self._parse_gold(snap, detections)
        self._parse_level_and_pop(snap, detections)

        if snap.state == ScreenState.PREP_PHASE:
            snap.shop_is_open = self._detect_shop_open(detections)
            snap.occupied_bench_slots = self._detect_occupied_bench_slots(frame_bgr)
            snap.bench_unit_roles = self._detect_bench_unit_roles(frame_bgr, snap.occupied_bench_slots)
            snap.bench_unit_names, snap.bench_unit_costs = self._identify_slots(
                frame_bgr, self.layout.bench_slots, snap.occupied_bench_slots
            )
            snap.bench_unit_stars = {
                idx: detect_card_star_tier(
                    frame_bgr,
                    (self.layout.bench_slots[idx][0], self.layout.bench_slots[idx][1]),
                )
                for idx in snap.occupied_bench_slots
                if idx < len(self.layout.bench_slots)
            }
            # Backline centers 6 slots (0.313..0.688) through Lv.9 (4 front + 6 back = 10 slots!);
            # only expands to 7 backline slots when pop_max >= 10!
            if snap.pop_max is None or snap.pop_max <= 9:
                back_coords = [
                    [0.313, 0.615],
                    [0.388, 0.615],
                    [0.463, 0.615],
                    [0.538, 0.615],
                    [0.613, 0.615],
                    [0.688, 0.615],
                ]
            else:
                back_coords = list(self.layout.backline_slots)
            snap.active_backline_coords = back_coords

            snap.occupied_frontline_slots = self._detect_occupied_board_slots(frame_bgr, self.layout.frontline_slots)
            snap.frontline_unit_roles = self._detect_frontline_unit_roles(frame_bgr, snap.occupied_frontline_slots)
            snap.occupied_backline_slots = self._detect_occupied_board_slots(frame_bgr, back_coords)
            self._parse_free_refreshes(snap, detections)
            if not snap.shop_is_open:
                snap.frontline_unit_names, snap.frontline_unit_costs = self._identify_slots(
                    frame_bgr, self.layout.frontline_slots, snap.occupied_frontline_slots
                )
                snap.backline_unit_names, snap.backline_unit_costs = self._identify_slots(
                    frame_bgr, back_coords, snap.occupied_backline_slots
                )
                snap.frontline_item_counts = {
                    idx: detect_unit_item_count(frame_bgr, (self.layout.frontline_slots[idx][0], self.layout.frontline_slots[idx][1]))
                    for idx in snap.occupied_frontline_slots
                    if idx < len(self.layout.frontline_slots)
                }
                snap.backline_item_counts = {
                    idx: detect_unit_item_count(frame_bgr, (back_coords[idx][0], back_coords[idx][1]))
                    for idx in snap.occupied_backline_slots
                    if idx < len(back_coords)
                }
                snap.loot_orb_points = self._detect_loot_orbs(frame_bgr)
                snap.occupied_equip_slots = self._detect_occupied_equip_slots(frame_bgr)
                snap.occupied_consumable_slots = self._detect_occupied_consumable_slots(frame_bgr)
                # Never mistake an open equipment tooltip (e.g. 武器大师 green icon + red portrait in tooltip)
                # for the inline '[A]+[B]=[Res] [×] [✓]' synthesis confirmation bar!
                tooltip_open = any(
                    k in d.text
                    for d in detections
                    for k in ("简易装备", "进阶装备", "特权装备", "专属装备", "适配角色", "合成公式", "可合成列表")
                )
                snap.synthesis_confirm_point = (
                    None if tooltip_open else self._detect_synthesis_confirm_button(frame_bgr)
                )
                snap.has_unequipped_item_slot0 = 0 in snap.occupied_equip_slots
                # NOTE: The golden icon left of the wrench is a consumable tool (冶金炉 / 投影仪), NOT a supply chest!
                # Real equipment boxes drop on the bench with an "开启" button (handled by open_bench_box).
                snap.has_supply_box = False
            if snap.shop_is_open:
                snap.shop_slots = self._parse_shop(frame_bgr, detections)
            snap.bag_items = self._parse_bag_items(detections)
            snap.board_units = self._parse_board_units(detections)
        elif snap.state == ScreenState.BATTLE:
            snap.auto_battle_active = self._detect_auto_battle_active(frame_bgr)
        elif snap.state == ScreenState.BOND_ACTION:
            snap.choice_cards = self._parse_bond_action_cards(detections)
        elif snap.state == ScreenState.EQUIPMENT_BOX:
            # 简易/进阶/特权武装箱: 4 top-row square cards at y=0.12..0.34 (verified on frame_00002_TEA_BREAK)
            snap.choice_cards = self._parse_choice_cards(
                detections,
                w,
                h,
                slots=[
                    [0.24, 0.12, 0.37, 0.34],
                    [0.39, 0.12, 0.53, 0.34],
                    [0.54, 0.12, 0.68, 0.34],
                    [0.69, 0.12, 0.83, 0.34],
                ],
            )
        elif snap.state == ScreenState.ENCOUNTER_CHOICE:
            snap.choice_cards = self._parse_choice_cards(
                detections,
                w,
                h,
                slots=[[0.24, 0.23, 0.45, 0.72], [0.55, 0.23, 0.76, 0.72]],
            )
        elif snap.state == ScreenState.SUPPLY_DRAFT:
            snap.choice_cards = self._parse_choice_cards(detections, w, h, slots=self.layout.supply_slots)
        elif snap.state == ScreenState.PROTAGONIST_HALO:
            # Real S2 Protagonist Halo modal has Left card and Right card flanking the center board/pedestal
            snap.choice_cards = self._parse_choice_cards(
                detections,
                w,
                h,
                slots=[[0.11, 0.19, 0.31, 0.68], [0.69, 0.19, 0.89, 0.68]],
            )
            self._parse_halo_refresh_meta(snap, detections)
        elif snap.state == ScreenState.TEA_BREAK:
            snap.choice_cards = self._parse_tea_break_cards(detections, w, h)
        elif snap.state in (
            ScreenState.INVESTMENT_ENV,
            ScreenState.INVESTMENT_STRATEGY,
            ScreenState.ENCOUNTER_INTRO,
        ):
            snap.choice_cards = self._parse_choice_cards(detections, w, h)
            if snap.state == ScreenState.INVESTMENT_STRATEGY:
                self._parse_strategy_free_refreshes(snap, detections)

        return snap

    def _in_roi(self, det: TextDetection, roi_name: str, w: int, h: int) -> bool:
        roi = self.layout.rois.get(roi_name)
        if not roi:
            return False
        x1, y1, x2, y2 = self.layout.roi_to_px(roi, w, h)
        cx, cy = det.center_px
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def _classify_state(self, detections: List[TextDetection], frame_bgr: np.ndarray) -> ScreenState:
        joined = " ".join(d.text for d in detections)
        norm_all = normalize_zh(joined)

        # 0. Read-only info overlays, in-game Strategy/Guide pages, unit-detail drawer & accidental exit modal — close immediately!
        if any(
            k in norm_all
            for k in [
                "位面详情",
                "敌方信息",
                "主角光环与奇遇详情",
                "奇遇详情",
                "是否中断挑战",
                "放弃并结算",
                "攻略详情",
                "热门攻略",
                "前往攻略广场",
                "应用攻略",
                "复制攻略码",
                "开拓商店",
                "开拓银轨商店",
                "剩余开拓力",
                "推荐装备",
                "次选装备",
                "推荐光环",
            ]
        ) or (
            "出售" in norm_all
            and any(k in norm_all for k in ["详情", "推荐", "终结技", "战技", "天赋"])
        ) or (
            "角色详情" in norm_all and "购买" in norm_all and "刷新" not in norm_all
        ):
            return ScreenState.DIALOG_CONFIRM

        # 1. Difficulty selection / Mode Select / Main Hub Lobby (check BEFORE settlement because hub also shows "晋升"/"积分")
        if any(
            normalize_zh(k) in norm_all
            for k in [
                "开始对局",
                "继续对局",
                "进入标准博弈",
                "当前职级难度效果",
                "进入博弈",
                "选择难度",
                "开启挑战",
            ]
        ):
            return ScreenState.DIFFICULTY_SELECT
        if any(
            normalize_zh(k) in norm_all
            for k in ["开始货币战争", "继续货币战争", "开始博弈", "继续博弈"]
        ) or (
            all(normalize_zh(k) in norm_all for k in ["晋升等级", "羁绊链路"])
        ):
            return ScreenState.LOBBY

        # 2. Node victory / reward drop / go-to-settlement transition popup (check BEFORE end-of-run settlement!)
        # Guard against Investment Environment/Strategy cards whose descriptions mention "战利品" (e.g. 经济过热)!
        if (
            "投资环境" not in norm_all
            and "投资策略" not in norm_all
            and (
                any(
                    normalize_zh(k) in norm_all
                    for k in [
                        "点击空白加速",
                        "点击空白处继续",
                        "点击任意位置继续",
                        "点击空白关闭",
                        "获得奖励",
                        "战利品",
                        "领取奖励",
                        "获得金币总览",
                        "领取茶歇奖励",
                        "茶歇奖励",
                        "前往结算",
                        "职级提升",
                        "晋升成功",
                        "段位晋升",
                        "新职级解锁",
                        "晋升奖励",
                        "领取晋升奖励",
                        "恭喜晋升",
                        "提示：",
                        "重选主角光环",
                    ]
                )
                or ("挑战成功" in norm_all and ("挑战进度" in norm_all or "继续挑战" in norm_all))
                or ("返回备战界面" in norm_all and "开启" in norm_all and "购买经验" not in norm_all)
            )
        ):
            return ScreenState.REWARD_DROP

        # 3. End-of-run settlement / victory / defeat / summary screens
        # Guard against Investment Strategy cards whose description mentions "伤害统计" (e.g. 榜样的力量·彩),
        # while STILL recognizing Victory Settlement Page 1 which displays "投资环境&投资策略" & "主角光环" panels!
        settlement_kws = [
            "对局结束",
            "对局结算",
            "对局胜利",
            "对局评价",
            "对局完成",
            "对局未完成",
            "挑战失败",
            "本次收益",
            "职级晋升",
            "最终评分",
            "再次挑战",
            "退出博弈",
            "奖励信息",
            "我的阵容",
            "下一页",
            "返回货币战争",
            "伤害统计",
            "阵容价值",
        ]
        if (
            any(normalize_zh(k) in norm_all for k in settlement_kws)
            and "请选择投资策略" not in norm_all
            and "请选择投资环境" not in norm_all
            and "返回备战界面" not in norm_all
        ):
            return ScreenState.SETTLEMENT

        # 4. Protagonist halo modal (S2 主角光环 — do NOT match "选择主角" button or "主角光环的追踪" toast on prep screen!)
        if (
            any(k in norm_all for k in ["获得主角光环", "主角光环", "尚未选择主角", "赋予光环", "成为主角"])
            and "追踪" not in norm_all
            and "购买经验" not in norm_all
        ):
            return ScreenState.PROTAGONIST_HALO

        # 5. Investment environment / strategy / supply draft / bond drawer / encounter choice / tea break modals
        # Check BEFORE PREP_PHASE because modals still show top-left "备战阶段" and "返回备战界面"!
        if (
            any(k in norm_all for k in ["选择2个角色进行共舞", "请选择2名共舞", "进行共舞", "我来当", "骇入效果", "孩入效果"])
            or ("确认选择" in norm_all and "详情" in norm_all)
        ):
            return ScreenState.BOND_ACTION
        if "遭遇节点" in norm_all or ("遭遇其一" in norm_all and "奖励预览" in norm_all):
            return ScreenState.ENCOUNTER_CHOICE
        if any(k in norm_all for k in ["补给阶段", "角色详情"]) and "已选择" in norm_all:
            return ScreenState.SUPPLY_DRAFT
        if "补给阶段" in norm_all:
            return ScreenState.SUPPLY_DRAFT
        if any(k in norm_all for k in ["投资环境", "本局环境"]) and "购买经验" not in norm_all:
            return ScreenState.INVESTMENT_ENV
        if any(k in norm_all for k in ["投资策略", "选择策略"]) and "购买经验" not in norm_all:
            return ScreenState.INVESTMENT_STRATEGY
        # Do NOT misclassify an open shop selling "阿哈·简易武装箱" (which shows "刷新" / "收起" / "购买经验")!
        if any(k in norm_all for k in ["武装箱", "请选择1个", "选择装备"]) and "刷新" not in norm_all and "收起" not in norm_all:
            return ScreenState.EQUIPMENT_BOX
        # Do NOT misclassify 1-8 / 2-6 prep screen (which has a "幕后茶歇" button instead of "出战" alongside "购买经验"/"商店")!
        if (
            any(
                k in norm_all
                for k in ["幕后茶歇", "茶歇补给", "武器补给", "享用茶歇", "狼的诱惑", "不死狼", "委托内容"]
            )
            and "购买经验" not in norm_all
            and "商店" not in norm_all
        ):
            return ScreenState.TEA_BREAK
        if any(k in norm_all for k in ["奇遇伙伴", "本局奇遇", "苍天航路", "奇遇揭晓"]):
            return ScreenState.ENCOUNTER_INTRO

        # 6. Prep phase (shop + refresh/level/fight buttons or 备战阶段)
        prep_kws = ["备战阶段", "刷新", "购买经验", "升阶", "出战", "开始战斗", "备战", "商店", "进入战斗", "前台区域"]
        prep_hits = sum(1 for k in prep_kws if normalize_zh(k) in norm_all)
        if prep_hits >= 2 or (
            any(k in norm_all for k in ["刷新", "备战", "购买经验"])
            and any(k in norm_all for k in ["出战", "开始战斗", "战斗", "商店"])
        ):
            return ScreenState.PREP_PHASE

        # 7. Active Battle (verified real combat HUD markers)
        battle_kws = [
            "总伤害",
            "我方行动中",
            "敌方行动中",
            "敌方回合",
            "行动值",
            "剩余行动值",
            "波次",
            "自动战斗",
            "第1波",
            "第2波",
            "倒计时",
            "当前波次",
        ]
        if any(normalize_zh(k) in norm_all for k in battle_kws):
            return ScreenState.BATTLE

        # 8. Generic confirm dialog
        if any(k in norm_all for k in ["确认", "确定"]) and len(detections) <= 12:
            return ScreenState.DIALOG_CONFIRM

        return ScreenState.UNKNOWN

    def _looks_like_battle_hud(self, frame_bgr: np.ndarray) -> bool:
        """Heuristic fallback: during combat, the bottom shop strip is absent and top-right icons appear."""
        if frame_bgr.size == 0:
            return False
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.layout.roi_to_px(self.layout.rois["battle_top_right"], w, h)
        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return False
        # High-contrast bright icons on top-right HUD (auto-battle / 2x / pause)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        bright_ratio = float(np.mean(gray > 215))
        return 0.01 < bright_ratio < 0.25

    def _extract_action_buttons(self, detections: List[TextDetection]) -> Dict[str, Tuple[int, int]]:
        button_map: Dict[str, List[str]] = {
            "return_max_rank": ["返回最高职级", "回到最高职级", "切换最高职级", "切换至最高职级"],
            "confirm_start": ["开始对局", "继续对局", "进入标准博弈", "进入博弈", "开启挑战", "开始挑战"],
            "start_game": ["开始货币战争", "继续货币战争", "进入标准博弈", "开始对局", "继续对局", "开始博弈", "继续博弈"],
            "start_battle": ["出战", "选择主角", "幕后茶歇", "开始战斗", "进入战斗", "迎战"],
            "open_shop": ["商店"],
            "close_shop": ["收起", "关闭商店"],
            "refresh_shop": ["刷新"],
            "buy_exp": ["购买经验"],
            "open_bench_box": ["开启"],
            "confirm": ["前往结算", "下一页", "继续挑战", "确认选择", "确认", "确定", "继续", "下一步", "开启", "选择"],
            "restart": ["再次挑战", "再来一局"],
            "back_lobby": ["返回货币战争", "退出博弈", "返回", "退出", "离开", "完成"],
            "skip": ["跳过"],
        }
        found: Dict[str, Tuple[int, int]] = {}
        for key, kws in button_map.items():
            candidates = detections
            if key == "confirm":
                # Real confirm buttons live in the lower half with short labels (exact "选择" allowed only at y>=0.70!)
                candidates = [
                    d
                    for d in detections
                    if d.center_norm[1] >= 0.45
                    and len(normalize_zh(d.text)) <= 4
                    and (normalize_zh(d.text) != "选择" or d.center_norm[1] >= 0.70)
                ]
            elif key == "start_battle":
                # Restrict to the actual big bottom-right button (never match tiny "幕后茶歇" on the top timeline!)
                candidates = [
                    d for d in detections if d.center_norm[0] >= 0.85 and d.center_norm[1] >= 0.55
                ]
            elif key == "back_lobby":
                # Real exit/finish buttons sit in the bottom half with short text (never match top-left "对局未完成" or "返回备战界面"!)
                candidates = [
                    d
                    for d in detections
                    if d.center_norm[1] >= 0.65
                    and len(normalize_zh(d.text)) <= 8
                    and "未完成" not in d.text
                ]
            elif key == "open_bench_box":
                candidates = [d for d in detections if d.center_norm[1] >= 0.75 and len(normalize_zh(d.text)) == 2]
            elif key == "open_shop":
                candidates = [d for d in detections if d.center_norm[1] >= 0.70 and len(normalize_zh(d.text)) <= 4]
            elif key == "refresh_shop":
                candidates = [d for d in detections if "刷新次数" not in d.text]
            det = OcrEngine.find_first(candidates, kws)
            if det is not None:
                found[key] = det.center_px
        return found

    def _parse_stage(self, snap: GameSnapshot, detections: List[TextDetection]) -> None:
        for det in detections:
            m = _STAGE_RE.search(det.text)
            if m and self._in_roi(det, "stage_indicator", snap.frame_width, snap.frame_height):
                snap.plane = int(m.group(1))
                snap.node = int(m.group(2))
                snap.stage_text = f"{snap.plane}-{snap.node}"
                return
        # Fallback: search anywhere on top 15% of screen
        for det in detections:
            if det.center_norm[1] <= 0.16:
                m = _STAGE_RE.search(det.text)
                if m:
                    snap.plane = int(m.group(1))
                    snap.node = int(m.group(2))
                    snap.stage_text = f"{snap.plane}-{snap.node}"
                    return

    def _parse_hp(self, snap: GameSnapshot, detections: List[TextDetection]) -> None:
        for det in detections:
            if not self._in_roi(det, "team_hp", snap.frame_width, snap.frame_height):
                continue
            m = _HP_PAIR_RE.search(det.text)
            if m:
                snap.hp = int(m.group(1))
                return
            nums = _INT_RE.findall(det.text)
            for raw in nums:
                val = int(raw)
                if 0 <= val <= 200:
                    snap.hp = val
                    return

    def _parse_gold(self, snap: GameSnapshot, detections: List[TextDetection]) -> None:
        # Prefer the bottom-most integer inside gold_display (next to the coin icon, below free-refresh count)
        gold_cands: List[Tuple[int, int]] = []
        for det in detections:
            if not self._in_roi(det, "gold_display", snap.frame_width, snap.frame_height):
                continue
            nums = _INT_RE.findall(det.text)
            if nums:
                gold_cands.append((det.center_px[1], int(nums[-1])))
        if gold_cands:
            gold_cands.sort(key=lambda pair: pair[0], reverse=True)
            snap.gold = gold_cands[0][1]

    def _parse_level_and_pop(self, snap: GameSnapshot, detections: List[TextDetection]) -> None:
        # 1. Level ("Lv.7"), max-level lock ("满级" e.g. from 控制规模), and EXP progress ("23/52", "1/72")
        pop_roi_key = "pop_display" if "pop_display" in self.layout.rois else "level_and_pop"
        for det in detections:
            if not self._in_roi(det, "level_and_pop", snap.frame_width, snap.frame_height):
                continue
            nt_lvl = normalize_zh(det.text)
            if "满级" in nt_lvl or nt_lvl == "max":
                snap.is_max_level = True
            if snap.level is None:
                m_lvl = _LVL_RE.search(det.text)
                if m_lvl:
                    snap.level = int(m_lvl.group(1))
                    continue
            if pop_roi_key != "level_and_pop" and snap.exp_needed is None:
                m_exp = _POP_RE.search(det.text)
                if m_exp:
                    e_cur = int(m_exp.group(1))
                    e_need = int(m_exp.group(2))
                    if 4 <= e_need <= 120 and 0 <= e_cur <= e_need:
                        snap.exp_current = e_cur
                        snap.exp_needed = e_need

        # 2. Pop ("0/3", "8/9") from dedicated top-center pop_display ROI
        for det in detections:
            if not self._in_roi(det, pop_roi_key, snap.frame_width, snap.frame_height):
                continue
            m_pop = _POP_RE.search(det.text)
            if m_pop:
                cur = int(m_pop.group(1))
                mx = int(m_pop.group(2))
                # The person silhouette icon beside "3/3" is sometimes OCR'd as leading "1" -> "13/3"
                if cur > mx and cur >= 10 and (cur % 10) <= mx:
                    cur = cur % 10
                snap.pop_current = cur
                snap.pop_max = mx
                return

    @staticmethod
    def _detect_shop_open(detections: List[TextDetection]) -> bool:
        """Detect whether the collapsible shop drawer is currently expanded."""
        for det in detections:
            if "刷新次数" in det.text:
                continue
            nt = normalize_zh(det.text)
            if any(normalize_zh(k) in nt for k in ["刷新", "锁定", "收起", "刷新商店"]):
                return True
        return False

    def _identify_slots(
        self,
        frame_bgr: np.ndarray,
        slot_coords: List[List[float]],
        occupied_slots: List[int],
    ) -> Tuple[Dict[int, str], Dict[int, int]]:
        """Match occupied card portraits against PortraitBank and detect each card's cost tier (1..5)."""
        names: Dict[int, str] = {}
        costs: Dict[int, int] = {}
        if frame_bgr.size == 0:
            return names, costs
        for idx in occupied_slots:
            if idx >= len(slot_coords):
                continue
            pt = (slot_coords[idx][0], slot_coords[idx][1])
            costs[idx] = detect_card_cost_tier(frame_bgr, pt)
            patch = extract_slot_portrait(frame_bgr, pt)
            matched = self.portrait_bank.match(patch)
            if matched is None:
                # Account for slight 3D perspective tilt on outer board slots (±9px vertical shift)
                matched = self.portrait_bank.match(extract_slot_portrait(frame_bgr, (pt[0], pt[1] - 0.010)))
            if matched is not None:
                names[idx] = matched[0]
        return names, costs

    def _detect_occupied_bench_slots(self, frame_bgr: np.ndarray) -> List[int]:
        """
        Detect which bottom bench slots hold a unit portrait.
        Verified on real 1600x900 frames: empty slots have mean~70, std~10; occupied portraits have mean>115, std>28.
        """
        if frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        occupied: List[int] = []
        for idx, pt in enumerate(self.layout.bench_slots):
            cx, cy = pt[0], pt[1]
            x1 = max(0, int((cx - 0.025) * w))
            x2 = min(w, int((cx + 0.025) * w))
            y1 = max(0, int((cy - 0.052) * h))
            y2 = min(h, int((cy + 0.052) * h))
            patch = frame_bgr[y1:y2, x1:x2]
            if patch.size == 0:
                continue
            if float(patch.mean()) > 110.0 and float(patch.std()) > 26.0:
                occupied.append(idx)
        return occupied

    @staticmethod
    def _detect_occupied_board_slots(frame_bgr: np.ndarray, slot_pts: List[List[float]]) -> List[int]:
        """
        Detect which frontline/backline board slots already hold a deployed unit.
        Verified on real frames: empty purple grid slots have HSV saturation ~160+; unit portraits have sat < 138.
        """
        if frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        occupied: List[int] = []
        for idx, pt in enumerate(slot_pts):
            cx, cy = pt[0], pt[1]
            x1 = max(0, int((cx - 0.020) * w))
            x2 = min(w, int((cx + 0.020) * w))
            y1 = max(0, int((cy - 0.025) * h))
            y2 = min(h, int((cy + 0.025) * h))
            patch = frame_bgr[y1:y2, x1:x2]
            if patch.size == 0:
                continue
            green_mean = float(patch[:, :, 1].mean())
            bright_mean = float(patch.mean())
            if green_mean >= 105.0 and bright_mean >= 140.0:
                occupied.append(idx)
        return occupied

    def _parse_free_refreshes(self, snap: GameSnapshot, detections: List[TextDetection]) -> None:
        """
        Detect genuine free shop refreshes (e.g. from '免费午餐' or free-roll strategies):
        - Never confuse the bottom-right interest badge (+1..+5) above the gold counter with free refreshes!
        - When the shop is open, inspect both the calibrated refresh-button area (0.74..0.94, 0.34..0.58)
          and a 130px neighborhood around the OCR-located refresh_shop button for '免费' or standalone '0'
          (including combined tokens like '刷新0' / '0刷新' / '免费刷新').
        """
        snap.free_refreshes = 0
        refresh_pt = snap.action_buttons.get("refresh_shop")
        for det in detections:
            t = det.text.strip()
            if not t or "刷新次数" in t:
                continue
            nx, ny = det.center_norm
            # Bottom-right closed/open shop button explicitly showing "免费" (never bare digits!)
            if 0.80 <= nx <= 0.91 and 0.76 <= ny <= 0.85 and "免费" in t:
                snap.free_refreshes = 1
                return
            if not snap.shop_is_open:
                continue
            in_refresh_zone = (0.74 <= nx <= 0.94 and 0.34 <= ny <= 0.58)
            near_refresh_btn = (
                refresh_pt is not None
                and abs(det.center_px[0] - refresh_pt[0]) <= 130
                and abs(det.center_px[1] - refresh_pt[1]) <= 90
            )
            if not (in_refresh_zone or near_refresh_btn):
                continue
            compact = re.sub(r"\s+", "", t)
            if (
                "免费" in compact
                or compact == "0"
                or re.search(r"(?:刷新|免费)0(?:\D|$)|(?:^|\D)0刷新", compact) is not None
            ):
                snap.free_refreshes = 1
                return

    def _detect_bench_unit_roles(self, frame_bgr: np.ndarray, occupied_slots: List[int]) -> Dict[int, str]:
        """
        Read each bench unit's top-right front/back positioning icon (■□=front, □■=back, ■■=both)
        using the exact calibrated center bands of the top square (y=0.795..0.799) vs bottom square (y=0.807..0.811),
        strictly excluding the portrait hair/face below y=0.815.
        Verified 8/8 (100%) on real frame_00008_PREP_PHASE_raw.png!
        """
        roles: Dict[int, str] = {}
        if frame_bgr.size == 0:
            return roles
        h, w = frame_bgr.shape[:2]
        for idx in occupied_slots:
            if idx >= len(self.layout.bench_slots):
                continue
            bx = self.layout.bench_slots[idx][0]
            x1 = max(0, int((bx + 0.015) * w))
            x2 = min(w, int((bx + 0.026) * w))
            top_patch = frame_bgr[int(0.795 * h) : int(0.800 * h), x1:x2]
            bot_patch = frame_bgr[int(0.806 * h) : int(0.811 * h), x1:x2]
            if top_patch.size == 0 or bot_patch.size == 0:
                roles[idx] = "both"
                continue
            top_mean = float(top_patch.mean())
            bot_mean = float(bot_patch.mean())
            if top_mean - bot_mean >= 20.0:
                roles[idx] = "front"
            elif bot_mean - top_mean >= 20.0:
                roles[idx] = "back"
            else:
                roles[idx] = "both"
        return roles

    def _detect_frontline_unit_roles(self, frame_bgr: np.ndarray, occupied_slots: List[int]) -> Dict[int, str]:
        """
        Detect misplaced 'back'-only units in the frontline using the game's native RED warning badge!
        Verified on frame_00001_PREP_PHASE_raw.png: valid frontline slots have red_ratio=0.0000;
        misplaced backline unit (爻光 at front[3]) has red_ratio=0.0884!
        """
        roles: Dict[int, str] = {}
        if frame_bgr.size == 0:
            return roles
        h, w = frame_bgr.shape[:2]
        for idx in occupied_slots:
            if idx >= len(self.layout.frontline_slots):
                continue
            fx = self.layout.frontline_slots[idx][0]
            x1 = max(0, int((fx + 0.015) * w))
            x2 = min(w, int((fx + 0.029) * w))
            patch = frame_bgr[int(0.312 * h) : int(0.352 * h), x1:x2]
            if patch.size == 0:
                roles[idx] = "front"
                continue
            b, g, r = cv2.split(patch)
            # Require true crimson red (g < 95, r-g > 90) AND NOT a bright-top frontline badge!
            red_mask = (
                (r > 160)
                & (g < 95)
                & (r.astype(int) - g.astype(int) > 90)
                & (r.astype(int) - b.astype(int) > 60)
            )
            red_ratio = float(red_mask.mean())
            bx1 = max(0, int((fx + 0.019) * w))
            bx2 = min(w, int((fx + 0.027) * w))
            top_m = float(frame_bgr[int(0.326 * h) : int(0.331 * h), bx1:bx2].mean())
            bot_m = float(frame_bgr[int(0.336 * h) : int(0.341 * h), bx1:bx2].mean())
            is_valid_front_badge = (top_m - bot_m) >= 20.0
            roles[idx] = "back" if (red_ratio >= 0.035 and not is_valid_front_badge) else "front"
        return roles

    def _detect_loot_orbs(self, frame_bgr: np.ndarray) -> List[Tuple[int, int]]:
        """
        Detect all real white/cyan/purple/gold crystal ores (晶矿) in the right-side drop zone.
        Uses Green-channel separation (crystal ores have G >= 190; purple arena floor has G < 130)
        so we collect 100% of ores for maximum gold interest without clicking empty floor.
        """
        if frame_bgr.size == 0 or "loot_orb_zone" not in self.layout.rois:
            return []
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.layout.roi_to_px(self.layout.rois["loot_orb_zone"], w, h)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return []
        b, g, r = cv2.split(roi)
        # Real crystal orbs have bright G>=200 without strong pink/red tile tint (r - g <= 55 excludes 1-1 red ripple tiles)
        mask = (
            (g >= 200)
            & ((b >= 195) | (r >= 205))
            & ((r.astype(int) - g.astype(int)) <= 55)
        ).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        orbs: List[Tuple[int, int, int]] = []
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if 150 <= area <= 14000:
                cx = int(round(centroids[lbl][0])) + x1
                cy = int(round(centroids[lbl][1])) + y1
                # Exclude the starry-sky triangle outside the slanted top-right arena rail (x > 0.825 & y < 0.25)
                if (cx / max(1, w)) > 0.825 and (cy / max(1, h)) < 0.25:
                    continue
                orbs.append((cx, cy, area))
        # Click largest (highest-tier blue/gold) crystal ores first!
        orbs.sort(key=lambda item: item[2], reverse=True)
        return [(cx, cy) for cx, cy, _area in orbs[:8]]

    def _detect_occupied_equip_slots(self, frame_bgr: np.ndarray) -> List[int]:
        """
        Detect which right-side equipment bag slots (0..5) currently hold a REAL item icon.
        Verified across 20 real 1600x900 frames:
          - Empty slot 0 (red/purple arena rail): G=91..98, edge=16..25
          - Shop-open smooth background: edge=3..6
          - Real occupied item icons (生命之环/量产型装甲/幸运星): G=135..235, edge=48..57, std=68..85
        """
        if frame_bgr.size == 0 or not self.layout.equipment_slots:
            return []
        h, w = frame_bgr.shape[:2]
        occupied: List[int] = []
        consecutive_empty = 0
        weak_prev: Optional[int] = None
        for idx, (ex, ey) in enumerate(self.layout.equipment_slots):
            x1, x2 = max(0, int((ex - 0.018) * w)), min(w, int((ex + 0.018) * w))
            y1, y2 = max(0, int((ey - 0.025) * h)), min(h, int((ey + 0.025) * h))
            patch = frame_bgr[y1:y2, x1:x2]
            if patch.size == 0:
                break
            green_mean = float(patch[:, :, 1].mean())
            bright_mean = float(patch.mean())
            val_mean = float(patch.max(axis=2).mean())
            std_val = float(patch.std())
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            edge_mean = float(cv2.Canny(gray, 60, 150).mean())
            # Color-agnostic icon check: catches red/purple/crimson items (e.g. 高周波电锯 G=108.9, bright=144.2, V=203.8)
            # while rejecting empty arena rail (bright<=113, V<=188, edge<=31.4) and smooth shop backdrop (edge<=6).
            is_item = (
                edge_mean >= 35.0
                and std_val >= 45.0
                and (green_mean >= 115.0 or (bright_mean >= 132.0 and val_mean >= 190.0))
            )
            if is_item:
                if weak_prev is not None:
                    occupied.append(weak_prev)
                    weak_prev = None
                occupied.append(idx)
                consecutive_empty = 0
            else:
                # Bag packs top-down: tolerate 1 unusually dark icon if the next slot is clearly occupied
                if edge_mean >= 28.0 and std_val >= 38.0 and weak_prev is None:
                    weak_prev = idx
                else:
                    weak_prev = None
                consecutive_empty += 1
                if consecutive_empty >= 2:
                    break
        return occupied

    def _detect_unequipped_item_slot0(self, frame_bgr: np.ndarray) -> bool:
        return 0 in self._detect_occupied_equip_slots(frame_bgr)

    @staticmethod
    def _detect_occupied_consumable_slots(frame_bgr: np.ndarray) -> List[int]:
        """
        Detect occupied consumable tool slots (0..2) immediately to the left of the infinite wrench (y=0.150):
          slot 0 = (0.920, 0.150), slot 1 = (0.880, 0.150), slot 2 = (0.840, 0.150).
        Consumables pack right-to-left from the wrench; stop at first empty slot.
        """
        if frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        occupied: List[int] = []
        for idx, cx in enumerate((0.920, 0.880, 0.840)):
            cy = 0.150
            x1, x2 = max(0, int((cx - 0.017) * w)), min(w, int((cx + 0.017) * w))
            y1, y2 = max(0, int((cy - 0.025) * h)), min(h, int((cy + 0.025) * h))
            patch = frame_bgr[y1:y2, x1:x2]
            if patch.size == 0:
                break
            green_mean = float(patch[:, :, 1].mean())
            bright_mean = float(patch.mean())
            val_mean = float(patch.max(axis=2).mean())
            std_val = float(patch.std())
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            edge_mean = float(cv2.Canny(gray, 60, 150).mean())
            if (
                edge_mean >= 35.0
                and std_val >= 45.0
                and (green_mean >= 115.0 or (bright_mean >= 132.0 and val_mean >= 190.0))
            ):
                occupied.append(idx)
            else:
                break
        return occupied

    @staticmethod
    def _detect_synthesis_confirm_button(frame_bgr: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Detect the inline equipment-synthesis confirmation green checkmark (✓) pill
        inside the golden-orange '[A] + [B] = [Result] [×] [✓]' bar on the right side of PREP_PHASE.
        Verified on real 1600x900 screenshot: green area=188px, white_pill_ratio=0.923, orange_bar_ratio=0.400.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        # Inline synthesis confirmation green ✓ ONLY appears below equipment_slots[0..5] (x=0.96, y=0.23..0.58)
        # Keep wider left margin (0.80*w) so we can verify the companion coral-red × white pill directly left of ✓!
        rx1, ry1 = int(0.80 * w), int(0.24 * h)
        rx2, ry2 = int(0.998 * w), int(0.68 * h)
        roi = frame_bgr[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        green_mask = (
            (hsv[:, :, 0] >= 50)
            & (hsv[:, :, 0] <= 92)
            & (hsv[:, :, 1] >= 75)
            & (hsv[:, :, 2] >= 110)
        ).astype(np.uint8)
        n_labels, _lbl, stats, centroids = cv2.connectedComponentsWithStats(green_mask)
        rh, rw = roi.shape[:2]
        min_green_x = int(0.89 * w)
        best_pt: Optional[Tuple[int, int]] = None
        best_area = 0
        for i in range(1, n_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 14:
                continue
            cx, cy = int(round(centroids[i][0])), int(round(centroids[i][1]))
            if rx1 + cx < min_green_x:
                continue
            pill = hsv[max(0, cy - 12) : min(rh, cy + 12), max(0, cx - 20) : min(rw, cx + 20)]
            bar = hsv[max(0, cy - 55) : min(rh, cy + 45), max(0, cx - 75) : min(rw, cx + 65)]
            left_cancel = hsv[max(0, cy - 18) : min(rh, cy + 18), max(0, cx - 130) : max(0, cx - 22)]
            if pill.size == 0 or bar.size == 0 or left_cancel.size == 0:
                continue
            white_ratio = float(((pill[:, :, 1] <= 50) & (pill[:, :, 2] >= 195)).mean())
            orange_ratio = float(
                ((bar[:, :, 0] >= 10) & (bar[:, :, 0] <= 35) & (bar[:, :, 1] >= 90) & (bar[:, :, 2] >= 150)).mean()
            )
            # Require companion white pill + coral-red × directly left of ✓ (eliminates green-on-gold bag icon false hits!)
            left_red_px = int(
                (
                    ((left_cancel[:, :, 0] <= 12) | (left_cancel[:, :, 0] >= 165))
                    & (left_cancel[:, :, 1] >= 75)
                    & (left_cancel[:, :, 2] >= 150)
                ).sum()
            )
            left_white_ratio = float(((left_cancel[:, :, 1] <= 50) & (left_cancel[:, :, 2] >= 195)).mean())
            if (
                white_ratio >= 0.35
                and orange_ratio >= 0.08
                and left_red_px >= 25
                and left_white_ratio >= 0.12
                and area > best_area
            ):
                best_area = area
                best_pt = (rx1 + cx, ry1 + cy)
        return best_pt

    @staticmethod
    def _detect_supply_box(frame_bgr: np.ndarray) -> bool:
        """Detect unopened golden equipment supply chest (武装箱) to the left of the infinite wrench."""
        if frame_bgr.size == 0:
            return False
        h, w = frame_bgr.shape[:2]
        patch = frame_bgr[int(0.115 * h) : int(0.185 * h), int(0.900 * w) : int(0.938 * w)]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        gold_mask = cv2.inRange(hsv, np.array([12, 110, 140]), np.array([35, 255, 255]))
        return float((gold_mask > 0).mean()) >= 0.22

    @staticmethod
    def _detect_auto_battle_active(frame_bgr: np.ndarray) -> bool:
        """Check whether the top-right Auto-Battle (∞) icon is already lit golden."""
        if frame_bgr.size == 0:
            return False
        h, w = frame_bgr.shape[:2]
        patch = frame_bgr[int(0.015 * h) : int(0.065 * h), int(0.89 * w) : int(0.94 * w)]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        gold_mask = cv2.inRange(hsv, np.array([15, 100, 140]), np.array([42, 255, 255]))
        return float((gold_mask > 0).mean()) >= 0.015

    def _parse_shop(self, frame_bgr: np.ndarray, detections: List[TextDetection]) -> List[ShopSlotInfo]:
        h, w = frame_bgr.shape[:2]
        slots: List[ShopSlotInfo] = []
        for idx, roi in enumerate(self.layout.shop_slots):
            x1, y1, x2, y2 = self.layout.roi_to_px(roi, w, h)
            slot_dets = [
                d for d in detections if x1 <= d.center_px[0] <= x2 and y1 <= d.center_px[1] <= y2
            ]
            combined = " ".join(d.text for d in slot_dets).strip()
            matched_unit = self.match_unit_name(combined)
            norm_combined = normalize_zh(combined)
            matched_bonds = [
                b for b in self.team.preferred_bonds if normalize_zh(b) in norm_combined
            ]

            # Parse card cost (1..7) — use isascii() because Python's str.isdigit() accepts Unicode '②' which fails int()!
            cost: Optional[int] = None
            for d in slot_dets:
                t_cost = d.text.strip()
                if t_cost.isascii() and t_cost.isdigit():
                    val = int(t_cost)
                    if 1 <= val <= 7:
                        cost = val
                        break

            highlighted = self._detect_slot_highlight(frame_bgr[y1:y2, x1:x2]) or any(
                k in norm_combined for k in ["推荐", "攻略", "目标"]
            )
            slots.append(
                ShopSlotInfo(
                    index=idx,
                    raw_text=combined,
                    matched_unit=matched_unit,
                    matched_bonds=matched_bonds,
                    cost=cost,
                    is_highlighted=highlighted,
                    is_empty=(not combined and not highlighted),
                    center_px=((x1 + x2) // 2, (y1 + y2) // 2),
                )
            )
        return slots

    @staticmethod
    def _detect_slot_highlight(patch_bgr: np.ndarray) -> bool:
        """Detect golden/amber official strategy-tracker glow around a shop card border."""
        if patch_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        # Golden-yellow glow (Hue 15..38, high Saturation & Value) on outer 10px border
        mask = cv2.inRange(hsv, np.array([15, 135, 180]), np.array([38, 255, 255]))
        h, w = mask.shape[:2]
        border = np.zeros_like(mask)
        t = max(4, min(12, min(h, w) // 10))
        border[:t, :] = 1
        border[-t:, :] = 1
        border[:, :t] = 1
        border[:, -t:] = 1
        border_pixels = max(1, int(np.sum(border > 0)))
        gold_pixels = int(np.sum((mask > 0) & (border > 0)))
        return (gold_pixels / border_pixels) >= 0.14

    @staticmethod
    def _parse_bond_action_cards(detections: List[TextDetection]) -> List[ChoiceCardInfo]:
        """
        Parse clickable cards inside a top bond/character drawer:
        - Silver Wolf hack console ("我来当（？）策划" / 骇入效果): 2 wide cards at x~0.41 and x~0.68, y~0.24
        - Dreamweave ("梦境交织" 共舞2人): portraits centered ~110px above each "详情" button
        """
        norm_all = normalize_zh(" ".join(d.text for d in detections))
        if any(k in norm_all for k in ["我来当", "骇入", "孩入", "数据拷贝仪", "病毒防火墙", "扑满病毒", "炫酷墨镜"]):
            # 2 wide cards: main clickable card body with title/description sits at y~0.33 (strictly left of 详情 button!)
            w = detections[0].frame_width if detections else 1600
            h = detections[0].frame_height if detections else 900
            boxes = [(0.28, 0.14, 0.54, 0.43), (0.55, 0.14, 0.81, 0.43)]
            cards: List[ChoiceCardInfo] = []
            for idx, (x1n, y1n, x2n, y2n) in enumerate(boxes):
                x1, y1, x2, y2 = int(x1n * w), int(y1n * h), int(x2n * w), int(y2n * h)
                card_dets = [
                    d for d in detections if x1 <= d.center_px[0] <= x2 and y1 <= d.center_px[1] <= y2
                ]
                texts = [d.text for d in card_dets]
                full = " ".join(texts)
                # Click directly on the card title/description body (y~0.33), avoiding the top floating icon & 详情 button
                body_dets = [d for d in card_dets if d.text.strip() != "详情" and d.center_norm[1] >= 0.28]
                click_pt = body_dets[0].center_px if body_dets else (int((x1n + 0.10) * w), int(0.335 * h))
                cards.append(
                    ChoiceCardInfo(
                        index=idx,
                        title=texts[0] if texts else f"骇入选项{idx + 1}",
                        full_text=full,
                        is_uncollected=True,
                        center_px=click_pt,
                    )
                )
            return cards

        detail_btns = sorted(
            [d for d in detections if d.text.strip() == "详情" and 0.30 <= d.center_norm[1] <= 0.48],
            key=lambda d: d.center_px[0],
        )
        selected_badges = [d for d in detections if "已选" in d.text and d.center_norm[1] <= 0.48]
        cards = []
        for idx, btn in enumerate(detail_btns):
            cx = btn.center_px[0]
            cy = max(120, btn.center_px[1] - 110)
            is_selected = any(abs(b.center_px[0] - cx) <= 150 for b in selected_badges)
            col_dets = sorted(
                [
                    d
                    for d in detections
                    if abs(d.center_px[0] - cx) <= 165
                    and 0.10 <= d.center_norm[1] <= 0.46
                    and d.text.strip() not in ("详情", "已选择", "已选")
                ],
                key=lambda d: (d.bbox_px[1], d.bbox_px[0]),
            )
            col_texts = [d.text.strip() for d in col_dets if d.text.strip()]
            title = col_texts[0] if col_texts else ("已选" if is_selected else f"羁绊选项{idx + 1}")
            full = " ".join(col_texts) if col_texts else ("已选择" if is_selected else "未选择")
            cards.append(
                ChoiceCardInfo(
                    index=idx,
                    title=title,
                    full_text=full,
                    is_uncollected=not is_selected,
                    center_px=(cx, cy),
                )
            )
        return cards

    def _parse_tea_break_cards(
        self,
        detections: List[TextDetection],
        w: int,
        h: int,
    ) -> List[ChoiceCardInfo]:
        """
        Parse S2 幕后茶歇 screens:
        1) Main Tea Break Hub (left card e.g. 狼的诱惑 / 聊一聊, right card 享用茶歇 / 摇一摇)
        2) Right-side NPC dialogue/commission options (e.g. 狼的诱惑 -> 跌跌撞撞II / 三星阵容 / 返回)
        3) Fallback 3-card layout
        """
        norm_all = normalize_zh(" ".join(d.text for d in detections))

        # Case 1: Main 2-card Tea Break Hub (ONLY when left/right hub cards actually contain OCR text!)
        if any(k in norm_all for k in ["享用茶歇", "摇一摇", "聊一聊"]):
            hub_slots = [
                ([0.09, 0.24, 0.32, 0.82], (int(round(0.200 * w)), int(round(0.775 * h)))),
                ([0.69, 0.24, 0.92, 0.82], (int(round(0.799 * w)), int(round(0.775 * h)))),
            ]
            cards: List[ChoiceCardInfo] = []
            non_empty_hub = 0
            for idx, (roi, default_pt) in enumerate(hub_slots):
                x1, y1, x2, y2 = self.layout.roi_to_px(roi, w, h)
                card_dets = [
                    d for d in detections if x1 <= d.center_px[0] <= x2 and y1 <= d.center_px[1] <= y2
                ]
                card_dets.sort(key=lambda d: d.bbox_px[1])
                full_text = " ".join(d.text for d in card_dets).strip()
                if full_text:
                    non_empty_hub += 1
                title = card_dets[0].text if card_dets else f"茶歇选项{idx + 1}"
                # Click the bottom button text (e.g. 摇一摇 / 聊一聊) if detected inside the card
                btn_det = next((d for d in reversed(card_dets) if d.center_norm[1] >= 0.72), None)
                click_pt = btn_det.center_px if btn_det is not None else default_pt
                cards.append(
                    ChoiceCardInfo(
                        index=idx,
                        title=title,
                        full_text=full_text,
                        is_uncollected=False,
                        center_px=click_pt,
                    )
                )
            if non_empty_hub >= 2:
                return cards

        # Case 1b: Tea Break sub-screen / reward / shake / leave action buttons anywhere in lower half (y >= 0.42)
        tea_btn_kws = (
            "摇一摇",
            "享用茶歇",
            "享用",
            "领取奖励",
            "领取",
            "离开茶歇",
            "离开",
            "返回备战",
            "继续",
            "确认",
            "确定",
            "跳过",
            "点击任意位置",
        )
        action_dets = [
            d
            for d in detections
            if d.center_norm[1] >= 0.42
            and any(k in normalize_zh(d.text) for k in tea_btn_kws)
        ]
        if action_dets:
            action_dets.sort(key=lambda d: (d.center_norm[1], d.center_norm[0]))
            return [
                ChoiceCardInfo(
                    index=idx,
                    title=d.text.strip(),
                    full_text=d.text.strip(),
                    is_uncollected=False,
                    center_px=d.center_px,
                )
                for idx, d in enumerate(action_dets)
            ]

        # Case 2: Right-side NPC dialogue options (e.g., 狼的诱惑 commission list at x >= 0.55, y >= 0.38)
        right_opts = [
            d
            for d in detections
            if d.center_norm[0] >= 0.55 and 0.38 <= d.center_norm[1] <= 0.86
        ]
        if right_opts:
            right_opts.sort(key=lambda d: (d.bbox_px[1], d.bbox_px[0]))
            groups: List[List[TextDetection]] = []
            gap_thresh = max(28, int(round(0.032 * h)))
            for det in right_opts:
                if not groups:
                    groups.append([det])
                    continue
                prev_bottom = max(item.bbox_px[3] for item in groups[-1])
                if det.bbox_px[1] - prev_bottom > gap_thresh:
                    groups.append([det])
                else:
                    groups[-1].append(det)
            cards = []
            for idx, grp in enumerate(groups):
                full_text = " ".join(item.text for item in grp).strip()
                title = grp[0].text
                y_mid = (min(item.bbox_px[1] for item in grp) + max(item.bbox_px[3] for item in grp)) // 2
                # Click safely inside the wide right-side dark-blue dialogue option pill (x ~ 0.70)
                cx = max(int(round(0.68 * w)), grp[0].center_px[0])
                cards.append(
                    ChoiceCardInfo(
                        index=idx,
                        title=title,
                        full_text=full_text,
                        is_uncollected=False,
                        center_px=(min(cx, int(round(0.84 * w))), y_mid),
                    )
                )
            return cards

        return self._parse_choice_cards(detections, w, h)

    @staticmethod
    def _parse_strategy_free_refreshes(snap: GameSnapshot, detections: List[TextDetection]) -> None:
        """Parse free per-card '刷新次数1' buttons below the 3 Investment Strategy cards (y >= 0.74)."""
        for det in detections:
            if "刷新次数" in det.text and det.center_norm[1] >= 0.74:
                nums = _INT_RE.findall(det.text)
                if nums and int(nums[-1]) >= 1:
                    nx = det.center_norm[0]
                    slot_idx = 0 if nx < 0.36 else (1 if nx < 0.64 else 2)
                    snap.halo_refresh_buttons[slot_idx] = det.center_px
                    snap.halo_refreshes_left += int(nums[-1])

    @staticmethod
    def _parse_halo_refresh_meta(snap: GameSnapshot, detections: List[TextDetection]) -> None:
        """Parse remaining 1G refreshes ('1刷新还剩6次'), per-card refresh buttons, and held gold on PROTAGONIST_HALO."""
        for det in detections:
            m = _HALO_REFRESH_RE.search(det.text)
            if m:
                snap.halo_refreshes_left = int(m.group(1))
            if det.text.strip() == "刷新" and 0.62 <= det.center_norm[1] <= 0.78:
                slot_idx = 0 if det.center_norm[0] < 0.50 else 1
                snap.halo_refresh_buttons[slot_idx] = det.center_px
            if snap.gold is None and 0.63 <= det.center_norm[0] <= 0.78 and 0.84 <= det.center_norm[1] <= 0.92:
                nums = _INT_RE.findall(det.text)
                if nums:
                    snap.gold = int(nums[-1])

    def _parse_choice_cards(
        self,
        detections: List[TextDetection],
        w: int,
        h: int,
        slots: Optional[List[List[float]]] = None,
    ) -> List[ChoiceCardInfo]:
        cards: List[ChoiceCardInfo] = []
        slot_boxes = slots if slots is not None else self.layout.choice_slots
        for idx, roi in enumerate(slot_boxes):
            x1, y1, x2, y2 = self.layout.roi_to_px(roi, w, h)
            card_dets = [
                d for d in detections if x1 <= d.center_px[0] <= x2 and y1 <= d.center_px[1] <= y2
            ]
            # Sort top-to-bottom so title appears first
            card_dets.sort(key=lambda d: d.bbox_px[1])
            full_text = " ".join(d.text for d in card_dets).strip()
            title = card_dets[0].text if card_dets else ""
            norm_full = normalize_zh(full_text)
            # Avoid matching bare "新" which false-triggers on "刷新"!
            is_new = any(k in norm_full for k in ["未收录", "未解锁"])
            cards.append(
                ChoiceCardInfo(
                    index=idx,
                    title=title,
                    full_text=full_text,
                    is_uncollected=is_new,
                    center_px=((x1 + x2) // 2, (y1 + y2) // 2),
                )
            )
        return cards

    def _parse_bag_items(self, detections: List[TextDetection]) -> List[Tuple[int, str]]:
        known_items = list(self.recipes.basic_items) + list(self.recipes.recipes.keys())
        norm_items = [(normalize_zh(n), n) for n in known_items]
        found: List[Tuple[int, str]] = []
        for idx, det in enumerate(detections):
            if not self._in_roi(det, "equipment_bag", det.frame_width, det.frame_height):
                continue
            nt = normalize_zh(det.text)
            for k, orig in norm_items:
                if k in nt:
                    found.append((idx, orig))
                    break
        return found

    def _parse_board_units(self, detections: List[TextDetection]) -> List[str]:
        units: List[str] = []
        for det in detections:
            if self._in_roi(det, "frontline_area", det.frame_width, det.frame_height) or self._in_roi(
                det, "backline_area", det.frame_width, det.frame_height
            ):
                matched = self.match_unit_name(det.text)
                if matched and matched not in units:
                    units.append(matched)
        return units

    def render_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        snap: GameSnapshot,
        save_path: Optional[Path] = None,
    ) -> np.ndarray:
        """Draw ROI boxes, shop slots, choice cards, and OCR detections for visual diagnostics."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # Draw configured ROIs in cyan
        for name, roi in self.layout.rois.items():
            x1, y1, x2, y2 = self.layout.roi_to_px(roi, w, h)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 220, 0), 1)
            cv2.putText(canvas, name, (x1 + 3, max(14, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)

        # Draw shop slots in green (bright yellow if highlighted)
        for idx, roi in enumerate(self.layout.shop_slots):
            x1, y1, x2, y2 = self.layout.roi_to_px(roi, w, h)
            color = (0, 255, 255) if (idx < len(snap.shop_slots) and snap.shop_slots[idx].is_highlighted) else (0, 220, 80)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # Draw OCR bounding boxes in magenta
        for det in snap.raw_texts:
            x1, y1, x2, y2 = det.bbox_px
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (220, 80, 255), 1)

        header = (
            f"STATE={snap.state.value} STAGE={snap.stage_text or '?'} "
            f"HP={snap.hp} GOLD={snap.gold} LV={snap.level} POP={snap.pop_current}/{snap.pop_max}"
        )
        cv2.rectangle(canvas, (0, 0), (w, 28), (15, 15, 20), -1)
        cv2.putText(canvas, header, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 180), 2)

        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), canvas)
        return canvas
