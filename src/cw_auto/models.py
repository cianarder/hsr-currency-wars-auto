from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ---------------------------
# Configuration Schemas
# ---------------------------

class WindowConfig(BaseModel):
    title_keywords: List[str] = Field(default_factory=lambda: ["崩坏：星穹铁道", "Honkai: Star Rail"])
    process_names: List[str] = Field(default_factory=lambda: ["StarRail.exe"])
    expected_width: int = 1600
    expected_height: int = 900
    allow_16_9_scaling: bool = True


class RuntimeConfig(BaseModel):
    default_team: str = "live:1"
    mode: str = "rank_a8"  # rank_a8 | collection
    dry_run: bool = False
    auto_restart_loop: bool = False
    max_runs: int = 0
    stall_timeout_sec: float = 45.0
    loop_interval_sec: float = 0.55
    action_delay_min_sec: float = 0.20
    action_delay_max_sec: float = 0.32
    save_debug_frames: bool = False


class SafetyConfig(BaseModel):
    start_hotkey: str = "F7"
    emergency_stop_hotkey: str = "F8"
    pause_toggle_hotkey: str = "F9"
    pause_on_user_mouse_move: bool = True
    user_mouse_move_threshold_px: int = 120


class A8RankRules(BaseModel):
    target_hp_for_plus3: int = 70
    low_hp_panic_threshold: int = 45
    auto_remake_on_counter_affix: bool = False
    dangerous_affixes: List[str] = Field(default_factory=list)


class BattleConfig(BaseModel):
    ensure_auto_battle: bool = True
    auto_battle_hotkey: str = "v"
    battle_poll_interval_sec: float = 2.0


class AIFallbackConfig(BaseModel):
    enabled: bool = False
    api_base: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-flash"
    stall_seconds: float = 8.0
    cooldown_seconds: float = 6.0
    max_calls_per_stall: int = 3
    auto_learn_rules: bool = True
    timeout_sec: float = 18.0


class SettingsConfig(BaseModel):
    window: WindowConfig = Field(default_factory=WindowConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    a8_rank_rules: A8RankRules = Field(default_factory=A8RankRules)
    battle: BattleConfig = Field(default_factory=BattleConfig)
    ai_fallback: AIFallbackConfig = Field(default_factory=AIFallbackConfig)


class ReferenceResolution(BaseModel):
    width: int = 1600
    height: int = 900


class LayoutConfig(BaseModel):
    reference_resolution: ReferenceResolution = Field(default_factory=ReferenceResolution)
    rois: Dict[str, List[float]]
    shop_slots: List[List[float]]
    choice_slots: List[List[float]]
    supply_slots: List[List[float]] = Field(
        default_factory=lambda: [
            [0.04, 0.24, 0.22, 0.74],
            [0.22, 0.24, 0.40, 0.74],
            [0.40, 0.24, 0.59, 0.74],
            [0.59, 0.24, 0.77, 0.74],
            [0.77, 0.24, 0.96, 0.74],
        ]
    )
    frontline_slots: List[List[float]]
    backline_slots: List[List[float]]
    bench_slots: List[List[float]]
    equipment_slots: List[List[float]]
    fallback_points: Dict[str, List[float]]

    @staticmethod
    def roi_to_px(roi: List[float], width: int, height: int) -> Tuple[int, int, int, int]:
        x1 = max(0, min(width - 1, int(round(roi[0] * width))))
        y1 = max(0, min(height - 1, int(round(roi[1] * height))))
        x2 = max(x1 + 1, min(width, int(round(roi[2] * width))))
        y2 = max(y1 + 1, min(height, int(round(roi[3] * height))))
        return x1, y1, x2, y2

    @staticmethod
    def point_to_px(pt: List[float], width: int, height: int) -> Tuple[int, int]:
        x = max(0, min(width - 1, int(round(pt[0] * width))))
        y = max(0, min(height - 1, int(round(pt[1] * height))))
        return x, y


class EquipmentRecipeBook(BaseModel):
    basic_items: List[str]
    protect_single_components_for: Dict[str, str] = Field(default_factory=dict)
    unique_or_non_stacking: List[str] = Field(default_factory=list)
    recipes: Dict[str, List[str]] = Field(default_factory=dict)

    def find_result(self, item_a: str, item_b: str) -> Optional[str]:
        pair = sorted([item_a, item_b])
        for result, comps in self.recipes.items():
            if sorted(comps) == pair:
                return result
        return None


class EconomyConfig(BaseModel):
    min_interest_gold: int = 50
    roll_start_level: int = 7
    target_level: int = 8
    max_level: int = 9
    panic_roll_hp: int = 55
    primary_carry_cost: int = 0  # Official rarity tier (1=白, 2=绿, 3=蓝, 4=紫, 5=金) of #1 Main Carry
    three_star_targets: List[str] = Field(default_factory=list)


class PhaseRoster(BaseModel):
    target_pop: int
    frontline: List[str] = Field(default_factory=list)
    backline: List[str] = Field(default_factory=list)

    @property
    def all_units(self) -> List[str]:
        return list(self.frontline) + list(self.backline)


class TeamEquipmentConfig(BaseModel):
    basic_priority: List[str] = Field(default_factory=list)
    advanced_priority: List[str] = Field(default_factory=list)
    unit_builds: Dict[str, List[str]] = Field(default_factory=dict)


class TeamConfig(BaseModel):
    id: str
    name: str
    source_id: str = ""
    strategy_code: str = ""
    pace: str = "fast_8"
    description: str = ""
    economy: EconomyConfig = Field(default_factory=EconomyConfig)
    phases: Dict[str, PhaseRoster]
    unit_aliases: Dict[str, List[str]] = Field(default_factory=dict)
    carry_priority: List[str] = Field(default_factory=list)
    preferred_bonds: List[str] = Field(default_factory=list)
    protagonist_halos: Dict[str, List[str]] = Field(default_factory=dict)
    equipment: TeamEquipmentConfig = Field(default_factory=TeamEquipmentConfig)
    preferred_strategies: List[str] = Field(default_factory=list)
    preferred_environments: List[str] = Field(default_factory=list)

    def all_known_units(self) -> List[str]:
        seen: List[str] = []
        for phase_key in ("early", "mid", "late"):
            phase = self.phases.get(phase_key)
            if not phase:
                continue
            for u in phase.all_units:
                if u not in seen:
                    seen.append(u)
        return seen


# ---------------------------
# Runtime Vision & FSM Models
# ---------------------------

class ScreenState(str, Enum):
    UNKNOWN = "UNKNOWN"
    LOBBY = "LOBBY"
    DIFFICULTY_SELECT = "DIFFICULTY_SELECT"
    ENCOUNTER_INTRO = "ENCOUNTER_INTRO"
    INVESTMENT_ENV = "INVESTMENT_ENV"
    INVESTMENT_STRATEGY = "INVESTMENT_STRATEGY"
    PROTAGONIST_HALO = "PROTAGONIST_HALO"
    TEA_BREAK = "TEA_BREAK"
    EQUIPMENT_BOX = "EQUIPMENT_BOX"
    BOND_ACTION = "BOND_ACTION"
    SUPPLY_DRAFT = "SUPPLY_DRAFT"
    ENCOUNTER_CHOICE = "ENCOUNTER_CHOICE"
    PREP_PHASE = "PREP_PHASE"
    BATTLE = "BATTLE"
    REWARD_DROP = "REWARD_DROP"
    SETTLEMENT = "SETTLEMENT"
    DIALOG_CONFIRM = "DIALOG_CONFIRM"


@dataclass
class TextDetection:
    text: str
    confidence: float
    bbox_px: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in client pixels
    frame_width: int = 1600
    frame_height: int = 900

    @property
    def center_px(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox_px
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def center_norm(self) -> Tuple[float, float]:
        cx, cy = self.center_px
        return cx / max(1, self.frame_width), cy / max(1, self.frame_height)


@dataclass
class ShopSlotInfo:
    index: int
    raw_text: str = ""
    matched_unit: Optional[str] = None
    matched_bonds: List[str] = field(default_factory=list)
    cost: Optional[int] = None
    is_highlighted: bool = False  # Official strategy tracker glow/tag
    is_empty: bool = False
    center_px: Tuple[int, int] = (0, 0)


@dataclass
class ChoiceCardInfo:
    index: int
    title: str = ""
    full_text: str = ""
    is_uncollected: bool = False  # Contains "未收录" / "NEW" badge for collection mode
    center_px: Tuple[int, int] = (0, 0)


@dataclass
class GameSnapshot:
    state: ScreenState = ScreenState.UNKNOWN
    frame_width: int = 1600
    frame_height: int = 900
    plane: int = 1
    node: int = 1
    stage_text: str = ""
    hp: Optional[int] = None
    gold: Optional[int] = None
    free_refreshes: int = 0
    level: Optional[int] = None
    is_max_level: bool = False
    exp_current: Optional[int] = None
    exp_needed: Optional[int] = None
    pop_current: Optional[int] = None
    pop_max: Optional[int] = None
    shop_slots: List[ShopSlotInfo] = field(default_factory=list)
    shop_is_open: bool = False
    occupied_bench_slots: List[int] = field(default_factory=list)
    bench_unit_roles: Dict[int, str] = field(default_factory=dict)  # slot_idx -> "front" | "back" | "both"
    bench_unit_names: Dict[int, str] = field(default_factory=dict)  # slot_idx -> matched canonical unit name
    bench_unit_costs: Dict[int, int] = field(default_factory=dict)  # slot_idx -> cost tier 1..5
    bench_unit_stars: Dict[int, int] = field(default_factory=dict)  # slot_idx -> star tier 1..3
    occupied_frontline_slots: List[int] = field(default_factory=list)
    frontline_unit_roles: Dict[int, str] = field(default_factory=dict)
    frontline_unit_names: Dict[int, str] = field(default_factory=dict)
    frontline_unit_costs: Dict[int, int] = field(default_factory=dict)
    frontline_item_counts: Dict[int, int] = field(default_factory=dict)
    occupied_backline_slots: List[int] = field(default_factory=list)
    active_backline_coords: List[List[float]] = field(default_factory=list)
    backline_unit_names: Dict[int, str] = field(default_factory=dict)
    backline_unit_costs: Dict[int, int] = field(default_factory=dict)
    backline_item_counts: Dict[int, int] = field(default_factory=dict)
    loot_orb_points: List[Tuple[int, int]] = field(default_factory=list)
    has_unequipped_item_slot0: bool = False
    occupied_equip_slots: List[int] = field(default_factory=list)
    occupied_consumable_slots: List[int] = field(default_factory=list)  # 0..2 left of wrench (0.920, 0.880, 0.840)
    synthesis_confirm_point: Optional[Tuple[int, int]] = None
    has_supply_box: bool = False
    auto_battle_active: bool = False
    choice_cards: List[ChoiceCardInfo] = field(default_factory=list)
    halo_refreshes_left: int = 0
    halo_refresh_buttons: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    bag_items: List[Tuple[int, str]] = field(default_factory=list)
    board_units: List[str] = field(default_factory=list)
    action_buttons: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    raw_texts: List[TextDetection] = field(default_factory=list)
    detected_affixes: List[str] = field(default_factory=list)

    @property
    def gold_to_next_level(self) -> Optional[int]:
        """Exact gold needed to reach the next level (4G per 4 EXP), or None if EXP is unread."""
        if self.exp_current is None or self.exp_needed is None or self.exp_needed <= self.exp_current:
            return None
        return int(math.ceil((self.exp_needed - self.exp_current) / 4.0) * 4)


@dataclass
class RunStats:
    runs_started: int = 0
    runs_completed: int = 0
    runs_plus3: int = 0
    runs_plus2: int = 0
    runs_plus1: int = 0
    runs_failed: int = 0
    last_hp: Optional[int] = None
    last_stage: str = "-"
    last_state: str = "IDLE"
