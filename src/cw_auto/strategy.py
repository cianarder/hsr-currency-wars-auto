from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from cw_auto.models import (
    ChoiceCardInfo,
    EquipmentRecipeBook,
    GameSnapshot,
    ScreenState,
    SettingsConfig,
    ShopSlotInfo,
    TeamConfig,
)
from cw_auto.ocr_engine import normalize_zh


@dataclass
class PrepDecision:
    """Action plan produced for a single preparation turn."""

    buy_shop_indices: List[int]
    should_level_up: bool = False
    should_refresh: bool = False
    synthesis_pair: Optional[Tuple[int, int, str]] = None  # (slot_a, slot_b, result_name)
    ready_for_battle: bool = False
    reason: str = ""


class StrategyEngine:
    """S2 Currency Wars decision engine tuned for A8-20 climbing and full-Jade collection."""

    def __init__(
        self,
        settings: SettingsConfig,
        team: TeamConfig,
        recipes: EquipmentRecipeBook,
    ) -> None:
        self.settings = settings
        self.team = team
        self.recipes = recipes
        self.built_unique_items: Set[str] = set()
        self.interest_cap_gold: int = max(50, self.team.economy.min_interest_gold)

    def reset_run(self) -> None:
        self.built_unique_items.clear()
        self.interest_cap_gold = max(50, self.team.economy.min_interest_gold)

    def current_phase_key(self, snap: GameSnapshot) -> str:
        lvl = snap.level or (snap.plane * 2 + 2)
        if snap.plane <= 1 and lvl <= 5:
            return "early"
        if snap.plane == 2 or lvl <= 7:
            return "mid"
        return "late"

    def desired_units_for_phase(self, phase_key: str) -> Tuple[List[str], List[str]]:
        phase = self.team.phases.get(phase_key) or self.team.phases["late"]
        return list(phase.frontline), list(phase.backline)

    # ---------------------------
    # Shop Card Scoring & Buying
    # ---------------------------

    def score_shop_slot(self, slot: ShopSlotInfo, snap: GameSnapshot) -> float:
        if slot.is_empty:
            return -1.0

        phase_key = self.current_phase_key(snap)
        phase_front, phase_back = self.desired_units_for_phase(phase_key)
        phase_units = set(phase_front + phase_back)
        late_units = set(self.team.phases["late"].all_units)

        unit = slot.matched_unit
        if unit:
            score = 0.0
            if unit in phase_units:
                score += 65.0
            elif unit in late_units:
                score += 55.0
            elif unit in self.team.all_known_units():
                score += 40.0

            if unit in self.team.carry_priority:
                rank = self.team.carry_priority.index(unit)
                score += max(12.0, 44.0 - rank * 8.0)

            if unit in self.team.economy.three_star_targets:
                score += 28.0

            if slot.is_highlighted:
                score += 15.0

            return score

        # Non-target off-team card:
        # From Plane 2 onward, enforce STRICT target-roster discipline so gold & bench slots go 100% into 2★/3★ cores!
        if snap.plane >= 2:
            return 0.0

        # In Plane 1 only, allow cheap (1-2 cost) primary-bond bodies to bridge early HP if we still lack early units
        primary_bonds = set(self.team.preferred_bonds[:2])
        primary_hits = sum(1 for b in slot.matched_bonds if b in primary_bonds)
        est_cost = slot.cost or 3
        score = 0.0
        if primary_hits > 0 and est_cost <= 2 and (snap.pop_current or 0) < 5:
            score += 28.0 * primary_hits
            if slot.is_highlighted:
                score += 18.0
        return score

    # ---------------------------
    # Board / Bench / Equipment Value Ranking
    # ---------------------------

    def is_target_unit(self, unit_name: Optional[str]) -> bool:
        return bool(unit_name and unit_name in self.team.all_known_units())

    def plan_slot_for_unit(
        self,
        unit_name: Optional[str],
        snap: Optional[GameSnapshot] = None,
        physical_role: Optional[str] = None,
        front_has_room: bool = False,
    ) -> Optional[Tuple[str, int]]:
        """
        Return the active Main Plan's exact 1-to-1 designated (zone, slot_index) for a hero:
          1. Late Frontline heroes ALWAYS take their exact 1-to-1 late.frontline slot from Turn 1
             (e.g. 银狼lv999 -> ('front', 0) even on 1-1).
          2. Physically 'both' heroes who are in the CURRENT phase's frontline (e.g. 火花 / 绯英 in
             early.frontline) stand in frontline while frontline still has open slots, so early/mid
             never collapses to a 1-hero frontline; once late.frontline fills all 4 frontline slots,
             they smoothly return to their exact 1-to-1 late.backline slot.
          3. Late Backline heroes (and all strict back-only heroes) take their late.backline slot.
          4. Early/Mid transition-only units fall back to mid -> early.
        """
        if not unit_name:
            return None
        late_phase = self.team.phases.get("late")
        if late_phase and unit_name in late_phase.frontline:
            return ("front", late_phase.frontline.index(unit_name))

        # Phase-aware frontline bridging for 'both' heroes (e.g. 火花 / 绯英 in early/mid frontline)
        if snap is not None and front_has_room and physical_role != "back":
            cur_phase = self.team.phases.get(self.current_phase_key(snap))
            if cur_phase and unit_name in cur_phase.frontline:
                return ("front", cur_phase.frontline.index(unit_name))

        if late_phase and unit_name in late_phase.backline:
            return ("back", late_phase.backline.index(unit_name))

        for phase_key in ("mid", "early"):
            phase = self.team.phases.get(phase_key)
            if not phase:
                continue
            if unit_name in phase.frontline:
                return ("front", phase.frontline.index(unit_name))
            if unit_name in phase.backline:
                return ("back", phase.backline.index(unit_name))
        return None

    def unit_board_value(
        self,
        unit_name: Optional[str],
        cost_tier: int = 1,
        zone: Optional[str] = None,
    ) -> float:
        """
        Strict Main-Plan Board Priority (ignores raw cost inflation!):
          Tier 1: #1 Main Carry (carry_priority[0])              -> ~2000
          Tier 2: #2 Main Carry (carry_priority[1])              -> ~1700
          Tier 3: Other Main-Plan Frontline heroes (1-to-1)      -> 1350..1550
          Tier 4: Main-Plan Backline heroes (in backline)        -> 950..1150 (in frontline: 620 -> yields to frontline!)
          Tier 5: Early/Mid transition heroes                    -> 480
          Tier 6: Off-team fillers (even 5-cost!)                -> 105..125
        """
        tier = max(1, min(5, cost_tier))
        if not unit_name or not self.is_target_unit(unit_name):
            return 100.0 + tier * 5.0

        late_phase = self.team.phases.get("late")
        in_late_front = bool(late_phase and unit_name in late_phase.frontline)
        in_late_back = bool(late_phase and unit_name in late_phase.backline)

        if unit_name in self.team.carry_priority:
            rank = self.team.carry_priority.index(unit_name)
            if rank == 0:
                score = 2000.0
            elif rank == 1:
                score = 1700.0
            elif in_late_front:
                score = 1520.0 - (rank - 2) * 40.0
            else:
                score = 1220.0 - (rank - 2) * 35.0
        elif in_late_front:
            idx = late_phase.frontline.index(unit_name)  # type: ignore[union-attr]
            score = 1420.0 - idx * 30.0
        elif in_late_back:
            idx = late_phase.backline.index(unit_name)  # type: ignore[union-attr]
            score = 1060.0 - idx * 20.0
        else:
            # Early/mid transition unit not in final late lineup
            score = 480.0 + tier * 5.0

        # Strictly enforce 1-to-1 Main Plan zone placement:
        # a backline-designated hero sitting in frontline (e.g. 绯英/火花) drops below ALL frontline plan heroes!
        if zone == "front" and in_late_back and not in_late_front:
            score = min(score, 620.0)
        elif zone == "back" and in_late_front and not in_late_back:
            score -= 220.0

        if unit_name in self.team.economy.three_star_targets:
            score += 60.0

        return score

    DEFENSIVE_ITEMS: Set[str] = {
        "量产型装甲",
        "生命之花",
        "很硬的甲",
        "自适应外骨骼",
        "痛觉阻断芯片",
        "光能盾牌",
        "掩体生成枪",
        "生命之环",
        "以牙还牙甲",
    }
    SILVERWOLF_EXCLUSIVES: Set[str] = {
        "数据拷贝仪",
        "扑满病毒",
        "炫酷墨镜",
        "病毒防火墙",
    }

    @classmethod
    def extract_item_name_from_texts(cls, texts: List[str]) -> Optional[str]:
        """Extract the canonical S2 equipment / Silver Wolf exclusive name from an opened bag tooltip."""
        joined = normalize_zh(" ".join(texts))
        if not joined:
            return None
        for ex in cls.SILVERWOLF_EXCLUSIVES:
            if normalize_zh(ex) in joined:
                return ex
        # Match longer / advanced names before shorter substrings
        for eq_name, _pts, _tag in sorted(cls.UNIVERSAL_EQUIPMENT_SCORES, key=lambda x: len(x[0]), reverse=True):
            if normalize_zh(eq_name) in joined:
                return eq_name
        return None

    def unit_equip_priority(
        self,
        unit_name: Optional[str],
        cost_tier: int = 1,
        item_name: Optional[str] = None,
        official_rec_tier: Optional[str] = None,
    ) -> float:
        """
        Rank which on-board unit should receive an equipment item first:
          1) Active Team Plan (主方案 unit_builds & carry_priority) ALWAYS has highest priority (+650 / +420)!
          2) For heroes/items NOT covered by the active team plan, uses the live in-game official
             recommendation dynamically read from the hero's '推荐' panel (official_rec_tier:
             'primary' -> +500 for 推荐装备, 'secondary' -> +320 for 次选装备) — zero hardcoded hero lists!
        """
        tier = max(1, min(5, cost_tier))
        if unit_name and unit_name in self.team.carry_priority:
            rank = self.team.carry_priority.index(unit_name)
            base = max(600.0, 1000.0 - rank * 100.0)
        elif self.is_target_unit(unit_name):
            base = 400.0 + tier * 20.0
        else:
            base = 50.0 + tier * 15.0

        # Priority #1: Active Team Plan (主方案)
        if item_name and unit_name and unit_name in self.team.equipment.unit_builds:
            norm_item = normalize_zh(item_name)
            unit_build = self.team.equipment.unit_builds[unit_name]
            norm_build = [normalize_zh(x) for x in unit_build]
            if norm_item in norm_build:
                idx = norm_build.index(norm_item)
                return base + max(420.0, 650.0 - idx * 25.0)
            for b_idx, adv_name in enumerate(unit_build):
                comps = self.recipes.recipes.get(adv_name)
                if comps and any(normalize_zh(c) == norm_item for c in comps):
                    return base + max(280.0, 420.0 - b_idx * 25.0)
            if item_name in self.DEFENSIVE_ITEMS and not any(x in self.DEFENSIVE_ITEMS for x in unit_build):
                return base - 650.0

        # Priority #2: Live in-game official recommendation (dynamically queried from the hero's 推荐 panel!)
        if official_rec_tier == "primary":
            return base + 500.0
        if official_rec_tier == "secondary":
            return base + 320.0

        # Still protect pure DPS carries in team plan from accidental tank gear when official rec didn't match
        if item_name and item_name in self.DEFENSIVE_ITEMS and unit_name in self.team.equipment.unit_builds:
            unit_build = self.team.equipment.unit_builds[unit_name]
            if not any(x in self.DEFENSIVE_ITEMS for x in unit_build):
                return base - 650.0

        return base

    def unit_sell_priority(
        self,
        unit_name: Optional[str],
        cost_tier: int = 1,
        star_tier: int = 1,
        is_pair: bool = False,
    ) -> float:
        """Higher score = sell FIRST when freeing bench space. Protects Main Carries (#1/#2), 3★ targets, 2★/3★ units, and pairs."""
        tier = max(1, min(5, cost_tier))
        star = max(1, min(3, star_tier))
        star_penalty = 500.0 if star >= 2 else 0.0
        pair_penalty = 350.0 if is_pair else 0.0
        if not self.is_target_unit(unit_name):
            # Off-team fillers are always sold first (cheapest 1★ first, still protect accidental 2★/4-5 cost)
            return 1000.0 - tier * 40.0 - star_penalty * 0.6
        if unit_name in self.team.economy.three_star_targets:
            return -1200.0 - star_penalty - pair_penalty
        if unit_name in self.team.carry_priority[:2]:
            # #1/#2 Main Carries (e.g. 银狼lv999, 星神★阿哈) MUST NEVER be out-protected by a 1-cost support pair!
            return -1000.0 - star_penalty - pair_penalty
        return 300.0 - self.unit_board_value(unit_name, tier) * 0.15 - star_penalty - pair_penalty

    # Universal S2 (入画奇航) equipment & privilege tier table so EQUIPMENT_BOX / SUPPLY_DRAFT never score 0.0
    UNIVERSAL_EQUIPMENT_SCORES: List[Tuple[str, float, str]] = [
        ("永动机", 90.0, "T0回能神装"),
        ("随便骰子", 86.0, "T0特权引擎"),
        ("反重力皮靴", 85.0, "T0变速神装"),
        ("高周波电锯", 80.0, "S主C暴击装"),
        ("火力风暴潮", 78.0, "S主C攻速装"),
        ("未唱名面具", 76.0, "S主C增伤装"),
        ("热血沸腾拳", 74.0, "S高频爆发装"),
        ("杀红眼", 74.0, "S暴击爆发装"),
        ("碎星斩舰刀", 72.0, "S物理输出装"),
        ("武器大师", 72.0, "S全能输出装"),
        ("战场进化手册", 72.0, "S成长输出装"),
        ("天基轨道炮", 70.0, "S核爆输出装"),
        ("冷笑话引擎", 70.0, "S欢愉引擎装"),
        ("电光履", 70.0, "S提速装"),
        ("星航履", 70.0, "S提速装"),
        ("光速螺旋桨", 70.0, "S拉条提速装"),
        ("动能激发剑", 68.0, "A+输出装"),
        ("反卫星狙击枪", 68.0, "A+输出装"),
        ("斩首行动", 68.0, "A+收割装"),
        ("虫洞掘进钻头", 68.0, "A+击破装"),
        ("电磁弹射器", 66.0, "A+拉条装"),
        ("蓄能帆", 66.0, "A+充能装"),
        ("绝对热量", 65.0, "A全队辅助装"),
        ("行星钻地弹", 64.0, "A脆弱增伤装"),
        ("胜利之旗", 62.0, "A全队光环装"),
        ("信心注入器", 60.0, "A辅助增益装"),
        ("追逐星辰", 60.0, "A辅助脆弱装"),
        ("步步生花", 58.0, "A续航辅助装"),
        ("物质分解液", 56.0, "A减防辅助装"),
        ("流星飞翼", 55.0, "A拉条辅助装"),
        ("闪光手榴弹", 52.0, "A功能装"),
        ("自适应外骨骼", 52.0, "B+前排坦装"),
        ("很硬的甲", 50.0, "B+前排坦装"),
        ("痛觉阻断芯片", 48.0, "B坦装"),
        ("掩体生成枪", 46.0, "B护盾装"),
        ("光能盾牌", 46.0, "B护盾装"),
        ("生命之环", 45.0, "B续航装"),
        ("以牙还牙甲", 44.0, "B反伤坦装"),
        # Basic components
        ("光能电池", 52.0, "核心散件"),
        ("轮滑鞋", 50.0, "核心散件"),
        ("幸运星", 48.0, "核心散件"),
        ("折叠小刀", 48.0, "核心散件"),
        ("以太钻头", 45.0, "散件"),
        ("和平手枪", 44.0, "散件"),
        ("生命之花", 38.0, "生存散件"),
        ("量产型装甲", 38.0, "生存散件"),
    ]

    @classmethod
    def has_known_equipment_text(cls, text: str) -> bool:
        norm = normalize_zh(text)
        if not norm:
            return False
        if any(k in norm for k in ("星徽", "特权", "武装箱")):
            return True
        return any(normalize_zh(name) in norm for name, _pts, _tag in cls.UNIVERSAL_EQUIPMENT_SCORES)

    # ---------------------------
    # Economy / Leveling / Rolling
    # ---------------------------

    def compute_reserve_gold(self, snap: GameSnapshot) -> Tuple[int, str]:
        """
        4-stage dynamic interest reserve for Currency Wars S2 (A5~A8-20 climbing):
          - Low-HP panic (HP <= panic threshold): 0G all-in survival
          - Plane 3 Final Boss / Endgame (3-5..3-7): 0G all-in
          - Plane 3 Early Stabilization (3-1..3-4): 20G (HP>=75) or 10G
          - Plane 2 Boss Spike (2-7): 30G (HP>=75) or 20G (never enter 2-7 Boss sitting on 50G!)
          - Plane 2 Early-Mid (2-1..2-6): interest_cap_gold (50G / 70G with 本金充裕) if HP>=70 else 30G
          - Plane 1 (1-1..1-9): interest_cap_gold (50G) to maximize early compound interest
        """
        hp = snap.hp if snap.hp is not None else 100
        econ = self.team.economy
        panic_hp = max(econ.panic_roll_hp, self.settings.a8_rank_rules.low_hp_panic_threshold)

        if hp <= panic_hp and (snap.plane >= 2 or hp <= 45):
            return 0, "低血保命梭哈"
        if snap.plane >= 3 and snap.node >= 5:
            return 0, "位面3决战清仓"
        if snap.plane >= 3:
            return (20, "位面3初期锁血") if hp >= 75 else (10, "位面3稳血发力")
        if snap.plane == 2 and snap.node >= 7:
            return (30, "2-7首领战补质量") if hp >= 75 else (20, "2-7首领战稳血")
        if snap.plane == 2:
            if hp >= self.settings.a8_rank_rules.target_hp_for_plus3:
                return self.interest_cap_gold, "位面2满息运营"
            return 30, "位面2控血保+3"
        return self.interest_cap_gold, "位面1速攒满息"

    def plan_prep_turn(
        self,
        snap: GameSnapshot,
        refreshes_used_this_node: int = 0,
        skipped_slots: Optional[Set[int]] = None,
        bench_tight: bool = False,
    ) -> PrepDecision:
        gold = snap.gold if snap.gold is not None else 0
        hp = snap.hp if snap.hp is not None else 100
        lvl = snap.level if snap.level is not None else 5
        econ = self.team.economy
        skip_set = skipped_slots or set()

        # 1. Pick all high-value shop cards we can afford — STRICTLY prioritizing #1 Main Carry first!
        top_carry = self.team.carry_priority[0] if self.team.carry_priority else None
        scored_slots = [
            (
                self.score_shop_slot(slot, snap) + (300.0 if top_carry and slot.matched_unit == top_carry else 0.0),
                slot,
            )
            for slot in snap.shop_slots
            if slot.index not in skip_set
        ]
        scored_slots.sort(key=lambda x: x[0], reverse=True)

        priority_when_tight = set(econ.three_star_targets) | set(self.team.carry_priority[:2])
        buy_indices: List[int] = []
        remaining_gold = gold
        for sc, slot in scored_slots:
            if sc < 40.0:
                continue
            # When bench is >=8/9 packed with target units, ONLY buy 3★ targets & top-2 carries (no buy->sell loops!)
            if bench_tight and slot.matched_unit not in priority_when_tight:
                continue
            est_cost = slot.cost or 3
            # In Plane 1 while healthy, never break a 10G interest bracket for a temporary off-team bridge unit
            if (
                slot.matched_unit is None
                and snap.plane <= 1
                and hp >= 75
                and snap.gold is not None
                and remaining_gold <= self.interest_cap_gold
                and (remaining_gold // 10) > ((remaining_gold - est_cost) // 10)
            ):
                continue
            if remaining_gold >= est_cost or snap.gold is None:
                buy_indices.append(slot.index)
                remaining_gold = max(0, remaining_gold - est_cost)

        if buy_indices:
            return PrepDecision(
                buy_shop_indices=buy_indices,
                reason=f"购买阵容目标牌槽位 {buy_indices}",
            )

        # 2. Check safe equipment synthesis if bag has known basic components
        synth = self.plan_equipment_synthesis(snap.bag_items)
        if synth is not None:
            return PrepDecision(
                buy_shop_indices=[],
                synthesis_pair=synth,
                reason=f"合成核心装备 {synth[2]}",
            )

        # 3. Always spend FREE refreshes first (zero cost, never breaks interest!)
        if snap.free_refreshes > 0 and refreshes_used_this_node < 8:
            return PrepDecision(
                buy_shop_indices=[],
                should_refresh=True,
                reason=f"存在免费刷新次数 ({snap.free_refreshes})，零成本刷新商店找核心牌",
            )

        # 4. Compute 4-stage dynamic interest reserve & exact EXP-to-level cost
        reserve_gold, stage_reason = self.compute_reserve_gold(snap)
        in_panic = reserve_gold == 0
        g_to_lvl = snap.gold_to_next_level
        is_boss_node = (
            (snap.plane == 1 and snap.node >= 9)
            or (snap.plane == 2 and snap.node >= 7)
            or (snap.plane >= 3 and snap.node >= 6)
        )

        # Helper: decide whether buying EXP right now gives an immediate/clean level-up (NO wasted partial EXP before Boss!)
        def can_cleanly_level(min_gold_after_lvl: int) -> bool:
            if g_to_lvl is not None:
                return remaining_gold >= g_to_lvl + min_gold_after_lvl
            # If EXP text wasn't visible on this frame, never buy blind partial EXP right before a Boss!
            if is_boss_node:
                return False
            return remaining_gold >= min_gold_after_lvl + 4

        # 5. Guide-Verified Leveling vs D-Rolling Tempo (Fast-8 vs Roll-6/Roll-7!)
        #    Skip ALL leveling branches whenever the game shows "满级" (e.g. 控制规模 capping at Lv.7 or max Lv.9/10)!
        is_fast_8 = self.team.pace == "fast_8"

        # 5a. Below roll_start_level (e.g. < Lv.7 for fast_8/roll_7, < Lv.6 for roll_6):
        #     Always push EXP above interest reserve; NEVER waste partial EXP right before a Boss!
        if not snap.is_max_level and lvl < econ.roll_start_level:
            if not is_boss_node and remaining_gold >= reserve_gold + 4:
                return PrepDecision(
                    buy_shop_indices=[],
                    should_level_up=True,
                    reason=f"{stage_reason}：当前 Lv.{lvl} < 启动等级 Lv.{econ.roll_start_level}，卡 {reserve_gold}G 利息升人口",
                )
            if can_cleanly_level(reserve_gold):
                return PrepDecision(
                    buy_shop_indices=[],
                    should_level_up=True,
                    reason=f"{stage_reason}：当前 Lv.{lvl} < 启动等级 Lv.{econ.roll_start_level}，保留 {reserve_gold}G 升级",
                )

        # 5b. Between roll_start_level and target_level (e.g. Lv.7 -> Lv.8):
        #   - 1/2/3-cost Main Carry comps (roll_5 / roll_6 / roll_7, e.g. Blue 3-cost 银狼lv999 / 遐蝶 at Lv.7,
        #     Green 2-cost 流萤 at Lv.6): STAY at peak-odds level in Plane 2 and slow-roll above 50G to hit
        #     high-star Main Carry FIRST; only push EXP to target_level once entering Plane 3 (3-1+)!
        #   - 4/5-cost Main Carry comps (fast_8, e.g. 5-cost 阿格莱雅): when healthy (HP >= 70) and NOT on a Boss,
        #     invest surplus gold above reserve_gold into EXP FIRST to reach Lv.8/Lv.9 peak odds!
        elif not snap.is_max_level and lvl < econ.target_level:
            if not is_boss_node and hp >= 70 and (is_fast_8 or snap.plane >= 3):
                # In Plane 3 early (3-1..3-4) or Plane 2 fast-8, push EXP above reserve_gold cleanly!
                if remaining_gold >= reserve_gold + 4:
                    return PrepDecision(
                        buy_shop_indices=[],
                        should_level_up=True,
                        reason=f"{stage_reason}：速8节奏(Lv.{lvl}→Lv.{econ.target_level})，卡 {reserve_gold}G 优先拉人口提5费概率",
                    )
                if snap.plane >= 3 and g_to_lvl is not None and remaining_gold >= g_to_lvl + 10:
                    return PrepDecision(
                        buy_shop_indices=[],
                        should_level_up=True,
                        reason=f"{stage_reason}：本回合可直达目标 Lv.{lvl + 1}（需{g_to_lvl}G），优先升人口",
                    )
            else:
                # Boss node / low HP / Plane 2 slow-roll comp: only level when it completes cleanly this turn!
                min_after = 0 if (snap.plane >= 3 and snap.node >= 7) else (8 if in_panic else max(reserve_gold, 12))
                if g_to_lvl is not None and remaining_gold >= g_to_lvl + min_after:
                    return PrepDecision(
                        buy_shop_indices=[],
                        should_level_up=True,
                        reason=f"{stage_reason}：本回合可直达目标 Lv.{lvl + 1}（需{g_to_lvl}G），优先升人口提概率",
                    )

        # 5c. Late-game push toward Lv.9 (max_level) in Plane 3 when healthy & rich:
        elif not snap.is_max_level and lvl < econ.max_level and snap.plane >= 3:
            min_after_9 = max(reserve_gold, 12)
            if g_to_lvl is not None and remaining_gold >= g_to_lvl + min_after_9:
                return PrepDecision(
                    buy_shop_indices=[],
                    should_level_up=True,
                    reason=f"{stage_reason}：经济充裕，直达 Lv.{lvl + 1}（需{g_to_lvl}G）补齐最终羁绊",
                )
            if not is_boss_node and snap.node <= 3 and hp >= 85 and remaining_gold >= reserve_gold + 20:
                return PrepDecision(
                    buy_shop_indices=[],
                    should_level_up=True,
                    reason=f"{stage_reason}：满血高经济(HP={hp}, Gold={remaining_gold})，提前投资经验冲 Lv.{lvl + 1}",
                )

        # 6. Paid Refresh (D-Roll) Decision
        # Never waste gold on paid rolls in Plane 1 unless HP <= 45!
        # When level is capped (e.g. 控制规模 满级 Lv.7), invest surplus gold above interest cap into D-rolling!
        can_paid_roll = (
            snap.plane >= 2 and (lvl >= econ.roll_start_level or snap.is_max_level)
        ) or (snap.plane >= 2 and (is_boss_node or in_panic)) or (snap.plane == 1 and in_panic)

        if snap.plane >= 3 or in_panic:
            max_rolls_per_node = 25
        elif is_boss_node:
            max_rolls_per_node = 14
        else:
            max_rolls_per_node = 6

        # If bench is packed (>=8/9) with ZERO off-team cards left to sell, stop burning gold on blind rolls!
        if bench_tight:
            max_rolls_per_node = min(max_rolls_per_node, 2 if (in_panic or is_boss_node) else 0)

        if can_paid_roll and refreshes_used_this_node < max_rolls_per_node:
            if remaining_gold >= reserve_gold + 2:
                return PrepDecision(
                    buy_shop_indices=[],
                    should_refresh=True,
                    reason=(
                        f"{stage_reason} (Lv.{lvl}, HP={hp}, Gold={remaining_gold}, 留息线={reserve_gold}G)，刷新搜核心牌"
                    ),
                )

        # 7. Nothing more to buy/upgrade -> ready for combat!
        return PrepDecision(
            buy_shop_indices=[],
            ready_for_battle=True,
            reason=f"备战完成 ({stage_reason}, Lv.{lvl}, HP={hp}, Gold={remaining_gold})，进入战斗",
        )

    # ---------------------------
    # 3-Choice Modal Scorer
    # ---------------------------

    def choose_best_card(self, state: ScreenState, cards: List[ChoiceCardInfo]) -> Tuple[int, str]:
        if not cards:
            return 0, "无卡片OCR信息，兜底选择第 1 项"

        scored = self.score_choice_cards(state, cards)
        best_idx, _best_score, best_reason = scored[0]

        # Dynamically track interest-cap-boosting investment strategies/environments (e.g. 本金充裕+ -> 70G)
        if state in (ScreenState.INVESTMENT_STRATEGY, ScreenState.INVESTMENT_ENV):
            chosen_card = next((c for c in cards if c.index == best_idx), None)
            if chosen_card is not None:
                chosen_norm = normalize_zh(f"{chosen_card.title} {chosen_card.full_text}")
                if any(k in chosen_norm for k in ["本金充裕", "利息上调", "利息上限", "财富自由"]):
                    self.interest_cap_gold = max(self.interest_cap_gold, 70)

        return best_idx, best_reason

    def plan_halo_refresh(
        self,
        snap: GameSnapshot,
        refreshes_done_this_modal: int = 0,
    ) -> Optional[Tuple[int, str]]:
        """
        Gold-balanced 1G Protagonist Halo refresh planner:
        - Always keeps the stronger Halo card untouched and only refreshes the weaker side!
        - Stops immediately once either side reaches S-tier (score >= 85).
        - Zero-interest-loss zone (Gold > interest_cap OR (Gold-1)//10 == Gold//10): refresh weaker side freely (up to 4x).
        - Below interest threshold: ONLY spend 1G (at most 2x) if BOTH cards are dead/mismatched (< 35 pts).
        """
        if (
            snap.state != ScreenState.PROTAGONIST_HALO
            or snap.halo_refreshes_left <= 0
            or len(snap.choice_cards) < 2
            or refreshes_done_this_modal >= 4
        ):
            return None

        scored = self.score_choice_cards(ScreenState.PROTAGONIST_HALO, snap.choice_cards)
        best_idx, best_score, _best_reason = scored[0]
        worst_idx, worst_score, _worst_reason = scored[-1]
        if worst_idx not in snap.halo_refresh_buttons:
            return None
        if best_score >= 85.0:
            return None

        gold = snap.gold
        if gold is None or gold < 1:
            return None

        reserve_gold, _ = self.compute_reserve_gold(snap)
        no_interest_loss = (gold > self.interest_cap_gold) or (
            gold - 1 >= reserve_gold and ((gold - 1) // 10 == gold // 10)
        )
        if no_interest_loss:
            return (
                worst_idx,
                f"当前最高分 {best_score:.0f}<85，持有{gold}G 刷1G不损利息，保优刷劣(留槽{best_idx + 1}刷槽{worst_idx + 1})",
            )
        if best_score < 35.0 and gold >= 15 and refreshes_done_this_modal < 2:
            return (
                worst_idx,
                f"两侧光环均不适配({best_score:.0f}/{worst_score:.0f})，花1G挽救光环",
            )
        return None

    def score_choice_cards(
        self,
        state: ScreenState,
        cards: List[ChoiceCardInfo],
    ) -> List[Tuple[int, float, str]]:
        if not cards:
            return [(0, 0.0, "无卡片OCR信息，兜底选择第 1 项")]

        is_collection_mode = self.settings.runtime.mode == "collection"
        results: List[Tuple[int, float, str]] = []

        for card in cards:
            score = 0.0
            reasons: List[str] = []
            text_norm = normalize_zh(f"{card.title} {card.full_text}")

            # Collection mode prioritizes uncollected encyclopedia entries ("未收录" / "NEW")
            if card.is_uncollected:
                bonus = 300.0 if is_collection_mode else 15.0
                score += bonus
                reasons.append(f"未收录+{int(bonus)}")

            if state == ScreenState.INVESTMENT_STRATEGY:
                score += self._match_keyword_list(text_norm, self.team.preferred_strategies, base=85.0, step=6.0)
                score += self._match_keyword_list(text_norm, self.team.preferred_bonds, base=35.0, step=4.0)
                # Semantic meta scoring from real OCR descriptions (guides: 榜样的力量/经济滚雪球/装备/复制 >> 固定数值箭)
                for strat_kw, pts, tag in [
                    ("榜样的力量", 95.0, "T0主C核心"),
                    ("后台强度提高", 45.0, "主C强度"),
                    ("前台强度提高", 45.0, "前台强度"),
                    ("真实伤害", 40.0, "真实伤害"),
                    ("最终伤害", 35.0, "终伤乘区"),
                    ("长期主义", 75.0, "T0经济"),
                    ("固定理财", 70.0, "T0理财"),
                    ("免费刷新", 45.0, "免费D牌"),
                    ("进入新节点时", 24.0, "每回合滚雪球"),
                    ("武装箱", 32.0, "装备补给"),
                    ("星徽", 32.0, "羁绊星徽"),
                    ("投影仪", 36.0, "复制追三"),
                    ("冶金炉", 26.0, "装备重铸"),
                    ("金币", 22.0, "经济"),
                    ("经验", 22.0, "经验"),
                    ("行动提前", 30.0, "全队拉条"),
                    ("能量", 25.0, "回能"),
                ]:
                    if normalize_zh(strat_kw) in text_norm:
                        score += pts
                        reasons.append(tag)
                if "基础伤害" in text_norm and "强度" not in text_norm and "真实伤害" not in text_norm:
                    score -= 15.0
                    reasons.append("固定伤害后期乏力-15")
                if any(k in text_norm for k in ["扣除", "损失生命", "生命值降低"]):
                    score -= 55.0
                    reasons.append("规避扣血策略-55")
            elif state == ScreenState.INVESTMENT_ENV:
                score += self._match_keyword_list(text_norm, self.team.preferred_environments, base=80.0, step=8.0)
                score += self._match_keyword_list(text_norm, self.team.preferred_bonds, base=35.0, step=4.0)
            elif state == ScreenState.PROTAGONIST_HALO:
                # 1) Prefer S-tier halos matching our top carry first, then fallback S-tier halos
                for rank, carry in enumerate(self.team.carry_priority):
                    halos = self.team.protagonist_halos.get(carry, [])
                    h_score = self._match_keyword_list(text_norm, halos, base=95.0 - rank * 12.0, step=8.0)
                    if h_score > 0:
                        score += h_score
                        reasons.append(f"核心光环({carry})")
                fallback_halos = self.team.protagonist_halos.get("_fallback", [])
                score += self._match_keyword_list(text_norm, fallback_halos, base=50.0, step=5.0)
                # 2) Semantic effect scoring from the real OCR card tags & description (never blind slot-1 fallback!)
                for halo_kw, pts, tag in [
                    ("输出", 32.0, "输出标签"),
                    ("后台强度提高", 28.0, "强度增益"),
                    ("前台强度", 28.0, "前台强度"),
                    ("翻倍", 20.0, "翻倍乘区"),
                    ("伤害提高", 25.0, "增伤"),
                    ("暴击", 18.0, "双暴"),
                    ("行动提前", 26.0, "拉条"),
                    ("速度", 22.0, "提速"),
                    ("额外回合", 30.0, "再动"),
                    ("能量", 20.0, "回能"),
                    ("羁绊", 24.0, "羁绊增益"),
                    ("倒计时", 18.0, "延后倒计时"),
                    ("金币", 16.0, "经济"),
                ]:
                    if normalize_zh(halo_kw) in text_norm:
                        score += pts
                        reasons.append(tag)
                if any(k in text_norm for k in ["治疗量", "护盾量"]) and "输出" not in text_norm:
                    score -= 30.0
                    reasons.append("非主C向-30")
            elif state == ScreenState.SUPPLY_DRAFT:
                # Guide-verified Supply Draft priority:
                #   Core Bond Emblem (核心星徽) > Team BIS Equipment > Universal S2 Equipment > Top Carries > Other Target Units!
                #   (Units can always be rolled in shop with gold; scarce equipment & emblems bottleneck A5-A8!)
                primary_bonds = self.team.preferred_bonds[:2]
                if "星徽" in text_norm and any(normalize_zh(b) in text_norm for b in primary_bonds):
                    score += 160.0
                    reasons.append("核心羁绊星徽+160")
                elif "星徽" in text_norm and any(normalize_zh(b) in text_norm for b in self.team.preferred_bonds):
                    score += 105.0
                    reasons.append("辅助羁绊星徽+105")
                score += self._match_keyword_list(text_norm, self.team.equipment.advanced_priority, base=125.0, step=6.0)
                score += self._match_keyword_list(text_norm, self.team.equipment.basic_priority, base=95.0, step=6.0)
                for eq_name, eq_pts, eq_tag in self.UNIVERSAL_EQUIPMENT_SCORES:
                    if normalize_zh(eq_name) in text_norm:
                        score += eq_pts * 0.75
                        reasons.append(f"{eq_tag}({eq_name})")
                        break
                score += self._match_keyword_list(text_norm, self.team.carry_priority[:2], base=80.0, step=10.0)
                score += self._match_keyword_list(text_norm, self.team.all_known_units(), base=45.0, step=3.0)
                score += self._match_keyword_list(text_norm, primary_bonds, base=30.0, step=5.0)
            elif state in (ScreenState.TEA_BREAK, ScreenState.EQUIPMENT_BOX):
                # Prefer team BIS equipment + complete S2 universal equipment tier list (never 0.0 fallback on real items!)
                tea_kws = (
                    self.team.equipment.advanced_priority[:8]
                    + self.team.equipment.basic_priority[:6]
                    + self.team.preferred_bonds
                    + ["武装箱", "星徽", "金币", "投影仪", "刷新", "经验"]
                )
                score += self._match_keyword_list(text_norm, tea_kws, base=75.0, step=4.0)
                for eq_name, eq_pts, eq_tag in self.UNIVERSAL_EQUIPMENT_SCORES:
                    if normalize_zh(eq_name) in text_norm:
                        score += eq_pts
                        reasons.append(f"{eq_tag}({eq_name})")
                        break
                if "特权" in text_norm:
                    score += 35.0
                    reasons.append("特权武装+35")
                if "推荐" in text_norm:
                    score += 55.0
                    reasons.append("官方推荐+55")
                if state == ScreenState.TEA_BREAK:
                    # On Tea Break Hub: prefer 享用茶歇 (回复20生命值) for safe HP >= 70 (+3 rank)
                    if any(k in text_norm for k in ["享用茶歇", "摇一摇", "回复", "生命值"]):
                        score += 95.0
                        reasons.append("茶歇回血+95")
                    # In 狼的诱惑 commission list: strongly avoid self-sabotage commissions (不完美通关/连败/掉血)!
                    if any(k in text_norm for k in ["不完美通关", "跌跌撞撞", "失败", "连败", "损失生命", "扣除生命"]):
                        score -= 140.0
                        reasons.append("规避坑人委托-140")
                    elif any(k in text_norm for k in ["三星", "3星", "完美通关", "连胜", "登场"]):
                        score += 75.0
                        reasons.append("顺路白嫖委托+75")
                    if text_norm == "返回":
                        score -= 20.0
                        reasons.append("兜底返回-20")

            # Universal high-value S2 bonuses
            for generic_kw, pts in [
                ("永动机", 28.0),
                ("特权", 22.0),
                ("财富宝钻", 30.0),
                ("星徽", 20.0),
                ("复制", 18.0),
                ("利息", 15.0),
                ("扩充团队", 20.0),
            ]:
                if normalize_zh(generic_kw) in text_norm:
                    score += pts

            # Penalize risky restriction traps (e.g. "躺平": disables shop buying/refreshing for 3 nodes)
            for trap_kw, penalty in [
                ("无法在商店购买", -80.0),
                ("无法刷新", -60.0),
                ("无法购买", -60.0),
            ]:
                if normalize_zh(trap_kw) in text_norm:
                    score += penalty
                    reasons.append("规避限制词条")

            reason_str = f"选中槽位 {card.index + 1} 「{card.title or '未知'}」(score={score:.1f} {' '.join(reasons)})"
            results.append((card.index, score, reason_str))

        results.sort(key=lambda item: item[1], reverse=True)
        return results

    @staticmethod
    def _match_keyword_list(text_norm: str, keywords: List[str], base: float, step: float) -> float:
        total = 0.0
        for idx, kw in enumerate(keywords):
            nk = normalize_zh(kw)
            if nk and nk in text_norm:
                total += max(10.0, base - idx * step)
        return total

    # ---------------------------
    # Equipment Synthesis Planner
    # ---------------------------

    def plan_equipment_synthesis(
        self,
        bag_items: List[Tuple[int, str]],
    ) -> Optional[Tuple[int, int, str]]:
        """
        Given bag items [(slot_idx, item_name), ...], return (slot_a, slot_b, result_name)
        for the highest-priority valid synthesis while protecting key single components (e.g. 光能电池 -> 永动机).
        """
        basic_set = set(self.recipes.basic_items)
        basics = [(idx, name) for idx, name in bag_items if name in basic_set]
        if len(basics) < 2:
            return None

        # Determine which single components should be protected
        protected_singles: Set[str] = set()
        for target_adv, comp_name in self.recipes.protect_single_components_for.items():
            if target_adv in self.team.equipment.advanced_priority and target_adv not in self.built_unique_items:
                count = sum(1 for _, n in basics if n == comp_name)
                if count == 1:
                    protected_singles.add(comp_name)

        best_plan: Optional[Tuple[int, int, str]] = None
        best_rank = 10**9

        for i in range(len(basics)):
            for j in range(i + 1, len(basics)):
                slot_a, name_a = basics[i]
                slot_b, name_b = basics[j]
                result = self.recipes.find_result(name_a, name_b)
                if not result:
                    continue
                if result in self.recipes.unique_or_non_stacking and result in self.built_unique_items:
                    continue
                if result not in self.team.equipment.advanced_priority:
                    continue
                rank = self.team.equipment.advanced_priority.index(result)
                # Do not consume a protected single component for a lower-priority item
                if (name_a in protected_singles or name_b in protected_singles) and rank > 1:
                    continue
                if rank < best_rank:
                    best_rank = rank
                    best_plan = (slot_a, slot_b, result)

        if best_plan is not None and best_plan[2] in self.recipes.unique_or_non_stacking:
            self.built_unique_items.add(best_plan[2])
        return best_plan
