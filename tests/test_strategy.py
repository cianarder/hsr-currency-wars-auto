from __future__ import annotations

from cw_auto.config_loader import ConfigBundle
from cw_auto.models import ChoiceCardInfo, GameSnapshot, ScreenState, ShopSlotInfo
from cw_auto.strategy import StrategyEngine
from fixtures import make_castorice_team, make_firefly_team, make_silverwolf_team


def test_silverwolf_buys_target_and_highlighted_cards() -> None:
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    engine = StrategyEngine(bundle.settings, team, bundle.recipes)

    snap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=2,
        hp=90,
        gold=56,
        level=7,
        shop_slots=[
            ShopSlotInfo(index=0, raw_text="无关角色", matched_unit=None, cost=2),
            ShopSlotInfo(index=1, raw_text="银狼lv999", matched_unit="银狼lv999", cost=3, is_highlighted=True),
            ShopSlotInfo(index=2, raw_text="星神★阿哈", matched_unit="星神★阿哈", cost=5),
            ShopSlotInfo(index=3, raw_text="空", is_empty=True),
            ShopSlotInfo(index=4, raw_text="火花", matched_unit="火花", cost=1),
        ],
    )
    decision = engine.plan_prep_turn(snap)
    assert 1 in decision.buy_shop_indices
    assert 2 in decision.buy_shop_indices
    assert 0 not in decision.buy_shop_indices


def test_economy_preserves_interest_when_healthy_and_panics_when_low_hp() -> None:
    bundle = ConfigBundle()
    team = make_castorice_team()  # roll_start_level=7, min_interest_gold=50
    engine = StrategyEngine(bundle.settings, team, bundle.recipes)

    # Healthy (HP=95) with 50G at Lv.7 -> should NOT break 50G interest to roll -> ready for battle
    healthy_snap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=2,
        hp=95,
        gold=50,
        level=7,
        shop_slots=[ShopSlotInfo(index=i, raw_text="杂鱼", cost=1) for i in range(5)],
    )
    d1 = engine.plan_prep_turn(healthy_snap, refreshes_used_this_node=0)
    assert d1.ready_for_battle is True
    assert d1.should_refresh is False

    # Low HP (HP=40) with 30G at Lv.7 -> panic roll to save A8 run!
    panic_snap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=2,
        hp=40,
        gold=30,
        level=7,
        shop_slots=[ShopSlotInfo(index=i, raw_text="杂鱼", cost=1) for i in range(5)],
    )
    d2 = engine.plan_prep_turn(panic_snap, refreshes_used_this_node=0)
    assert d2.should_refresh is True
    assert d2.ready_for_battle is False


def test_equipment_planner_protects_single_battery_and_builds_perpetual_engine() -> None:
    bundle = ConfigBundle()
    team = make_castorice_team()  # advanced_priority starts with 永动机
    engine = StrategyEngine(bundle.settings, team, bundle.recipes)

    # Only 1 battery + 1 flower -> should NOT waste battery on lower priority item if battery is protected
    # (Here 绝对热量 isn't even in castorice_summon.advanced_priority, and 信心注入器 is rank 5 > 1)
    plan_single = engine.plan_equipment_synthesis([(0, "光能电池"), (1, "幸运星")])
    assert plan_single is None

    # 2 batteries -> immediately synthesize 永动机!
    plan_double = engine.plan_equipment_synthesis([(0, "光能电池"), (1, "幸运星"), (2, "光能电池")])
    assert plan_double == (0, 2, "永动机")

    # Unique item guard: never synthesize a 2nd 永动机 in the same run
    plan_again = engine.plan_equipment_synthesis([(0, "光能电池"), (1, "光能电池")])
    assert plan_again is None


def test_choice_scorer_rank_vs_collection_mode() -> None:
    bundle = ConfigBundle()
    team = make_firefly_team()
    engine = StrategyEngine(bundle.settings, team, bundle.recipes)

    cards = [
        ChoiceCardInfo(index=0, title="普通补给", full_text="获得少量随机资源", is_uncollected=True),
        ChoiceCardInfo(index=1, title="战术义眼", full_text="提升击破与星核猎手战力", is_uncollected=False),
        ChoiceCardInfo(index=2, title="无关词条", full_text="毫无协同", is_uncollected=False),
    ]

    bundle.settings.runtime.mode = "rank_a8"
    idx_rank, _ = engine.choose_best_card(ScreenState.INVESTMENT_STRATEGY, cards)
    assert idx_rank == 1  # Prefers team synergy in rank_a8 mode

    bundle.settings.runtime.mode = "collection"
    idx_col, _ = engine.choose_best_card(ScreenState.INVESTMENT_STRATEGY, cards)
    assert idx_col == 0  # Prefers uncollected encyclopedia entry in collection mode


def test_strict_plane2_shop_discipline_and_unit_rankings() -> None:
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    engine = StrategyEngine(bundle.settings, team, bundle.recipes)

    # In Plane 2+, random off-team cards with secondary bonds or highlight must NOT be bought!
    snap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=3,
        hp=85,
        gold=54,
        level=7,
        shop_slots=[
            ShopSlotInfo(index=0, raw_text="星核猎手 流萤", matched_unit=None, matched_bonds=["星核猎手", "千星商会"], cost=4, is_highlighted=True),
            ShopSlotInfo(index=1, raw_text="欢愉 银狼lv999", matched_unit="银狼lv999", matched_bonds=["欢愉"], cost=4),
            ShopSlotInfo(index=2, raw_text="幻乐之主 星神★阿哈", matched_unit="星神★阿哈", matched_bonds=["欢愉"], cost=5),
            ShopSlotInfo(index=3, raw_text="无关 灵砂", matched_unit=None, matched_bonds=[], cost=1),
            ShopSlotInfo(index=4, is_empty=True),
        ],
    )
    decision = engine.plan_prep_turn(snap)
    assert decision.buy_shop_indices == [1, 2]
    assert 0 not in decision.buy_shop_indices

    # Combat value & equip priority: main carries >> other target units >> off-team fillers
    assert engine.unit_board_value("银狼lv999", 4, "front") > engine.unit_board_value("星神★阿哈", 5, "front")
    assert engine.unit_board_value("火花", 2, "back") > engine.unit_board_value(None, 5, "back")
    assert engine.unit_equip_priority("银狼lv999", 4) > engine.unit_equip_priority("花火", 2) > engine.unit_equip_priority(None, 4)

    # Sell priority: off-team fillers ALWAYS sold first; 3-star targets & top carries protected!
    assert engine.unit_sell_priority(None, 1) > engine.unit_sell_priority("真珠", 2) > engine.unit_sell_priority("银狼lv999", 4)


def test_deep_economy_4stage_tempo_and_no_waste_exp() -> None:
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    engine = StrategyEngine(bundle.settings, team, bundle.recipes)
    empty_shop = [ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)]

    # 1. Plane 1 (1-3): HP=100, Gold=31 -> never break 30G interest for a 2-cost off-team bridge card!
    p1_bridge = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=3,
        hp=100,
        gold=31,
        level=4,
        pop_current=3,
        pop_max=4,
        shop_slots=[
            ShopSlotInfo(index=0, raw_text="欢愉 过渡卡", matched_unit=None, matched_bonds=["欢愉"], cost=2, is_highlighted=True),
        ],
    )
    d_p1 = engine.plan_prep_turn(p1_bridge)
    assert d_p1.buy_shop_indices == []  # Protected 30G interest!
    assert d_p1.should_refresh is False  # Never paid-roll in Plane 1!
    assert d_p1.ready_for_battle is True

    # 2. Plane 2 Boss (2-7): Lv.7, EXP=23/52 (needs 32G to level), Gold=50, HP=87
    # MUST NOT buy wasted partial EXP; MUST break 50G -> 30G and roll for 2★ upgrades!
    p2_boss = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=7,
        hp=87,
        gold=50,
        level=7,
        exp_current=23,
        exp_needed=52,
        shop_slots=empty_shop,
    )
    assert p2_boss.gold_to_next_level == 32
    d_boss = engine.plan_prep_turn(p2_boss, refreshes_used_this_node=0)
    assert d_boss.should_level_up is False
    assert d_boss.should_refresh is True

    # 3. Plane 3 Panic (3-2): Lv.8, HP=35, Gold=35, already rolled 10 times -> MUST KEEP ROLLING (no 8-roll cap!)
    p3_panic = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=2,
        hp=35,
        gold=35,
        level=8,
        exp_current=8,
        exp_needed=72,
        shop_slots=empty_shop,
    )
    d_panic = engine.plan_prep_turn(p3_panic, refreshes_used_this_node=10)
    assert d_panic.should_refresh is True
    assert d_panic.ready_for_battle is False

    # 4. Plane 3 Final Boss (3-7): Lv.8, HP=80, Gold=48, EXP=40/72 (needs 32G -> leaves 16G!) -> level to 9 cleanly!
    p3_final = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=7,
        hp=80,
        gold=48,
        level=8,
        exp_current=40,
        exp_needed=72,
        shop_slots=empty_shop,
    )
    d_final_lvl = engine.plan_prep_turn(p3_final)
    assert d_final_lvl.should_level_up is True

    # 5. Picking 本金充裕+ raises dynamic interest_cap_gold from 50 -> 70
    engine.choose_best_card(
        ScreenState.INVESTMENT_STRATEGY,
        [
            ChoiceCardInfo(index=0, title="本金充裕+", full_text="最大利息上限提升", center_px=(300, 400)),
            ChoiceCardInfo(index=1, title="普通策略", full_text="无", center_px=(800, 400)),
        ],
    )
    assert engine.interest_cap_gold == 70
    reserve, _ = engine.compute_reserve_gold(GameSnapshot(plane=2, node=3, hp=90))
    assert reserve == 70


def test_halo_refresh_keeps_stronger_side_and_respects_gold_interest() -> None:
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    engine = StrategyEngine(bundle.settings, team, bundle.recipes)

    # 1. Gold=58 (>50 interest cap): Left is decent (输出, ~32), Right is weak (治疗量, ~-30) -> refresh RIGHT (1) at 0 interest cost!
    snap_zero_loss = GameSnapshot(
        state=ScreenState.PROTAGONIST_HALO,
        plane=1,
        node=9,
        hp=90,
        gold=58,
        halo_refreshes_left=6,
        halo_refresh_buttons={0: (392, 642), 1: (1291, 645)},
        choice_cards=[
            ChoiceCardInfo(index=0, title="普通输出", full_text="输出 暴击", center_px=(340, 420)),
            ChoiceCardInfo(index=1, title="纯奶光环", full_text="治疗量提高", center_px=(1260, 420)),
        ],
    )
    plan = engine.plan_halo_refresh(snap_zero_loss)
    assert plan is not None and plan[0] == 1

    # 2. Gold=50 (exact interest boundary) with decent 50-pt card -> DO NOT break 50G interest!
    snap_at_50 = GameSnapshot(
        state=ScreenState.PROTAGONIST_HALO,
        plane=1,
        node=9,
        hp=90,
        gold=50,
        halo_refreshes_left=6,
        halo_refresh_buttons={0: (392, 642), 1: (1291, 645)},
        choice_cards=[
            ChoiceCardInfo(index=0, title="普通输出", full_text="输出 暴击", center_px=(340, 420)),
            ChoiceCardInfo(index=1, title="纯奶光环", full_text="治疗量提高", center_px=(1260, 420)),
        ],
    )
    assert engine.plan_halo_refresh(snap_at_50) is None

    # 3. Already rolled S-tier 枯海行者 (>= 85 pts) -> STOP refreshing immediately even with 58G!
    snap_stier = GameSnapshot(
        state=ScreenState.PROTAGONIST_HALO,
        plane=1,
        node=9,
        hp=90,
        gold=58,
        halo_refreshes_left=6,
        halo_refresh_buttons={0: (392, 642), 1: (1291, 645)},
        choice_cards=[
            ChoiceCardInfo(index=0, title="枯海行者", full_text="输出 伤害提高", center_px=(340, 420)),
            ChoiceCardInfo(index=1, title="纯奶光环", full_text="治疗量提高", center_px=(1260, 420)),
        ],
    )
    assert engine.plan_halo_refresh(snap_stier) is None


def test_supply_draft_prioritizes_core_emblem_and_equipment_over_plain_unit() -> None:
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    engine = StrategyEngine(bundle.settings, team, bundle.recipes)

    cards = [
        ChoiceCardInfo(index=0, title="真珠", full_text="真珠 生命之花", center_px=(200, 450)),
        ChoiceCardInfo(index=1, title="无关角色", full_text="无关角色 幸运星", center_px=(500, 450)),
        ChoiceCardInfo(index=2, title="无关角色", full_text="无关角色 欢愉星徽", center_px=(800, 450)),
    ]
    idx_emblem, _ = engine.choose_best_card(ScreenState.SUPPLY_DRAFT, cards)
    assert idx_emblem == 2  # Core Bond Emblem (欢愉星徽) wins first!

    idx_equip, _ = engine.choose_best_card(ScreenState.SUPPLY_DRAFT, cards[:2])
    assert idx_equip == 1  # Core Basic Equipment (幸运星) beats plain target unit 真珠!


def test_victory_settlement_page1_not_misclassified_as_protagonist_halo() -> None:
    import numpy as np
    from cw_auto.models import TextDetection
    from cw_auto.vision import VisionAnalyzer

    bundle = ConfigBundle()
    team = make_silverwolf_team()
    analyzer = VisionAnalyzer(bundle.settings, bundle.layout, team, bundle.recipes)
    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)

    # Real Victory Settlement Page 1 contains both "主角光环" and "投资环境&投资策略" summary labels
    victory_dets = [
        TextDetection(text=t, confidence=1.0, bbox_px=(100, 100, 200, 130))
        for t in ["对局胜利", "职级晋升", "我的阵容", "奖励信息", "主角光环", "投资环境&投资策略", "下一页"]
    ]
    assert analyzer._classify_state(victory_dets, dummy) == ScreenState.SETTLEMENT

    # Real Investment Strategy modal with "榜样的力量·彩" ("伤害统计") must remain INVESTMENT_STRATEGY
    strategy_dets = [
        TextDetection(text=t, confidence=1.0, bbox_px=(100, 100, 200, 130))
        for t in ["投资策略", "请选择投资策略", "榜样的力量·彩", "上回合伤害统计第一的角色获得加成", "返回备战界面"]
    ]
    assert analyzer._classify_state(strategy_dets, dummy) == ScreenState.INVESTMENT_STRATEGY

    # Real Investment Environment modal with "经济过热" ("掉落更多战利品") must remain INVESTMENT_ENV (not REWARD_DROP!)
    env_dets = [
        TextDetection(text=t, confidence=1.0, bbox_px=(100, 100, 200, 130))
        for t in ["投资环境", "过剩经费", "经济过热", "次元扑满会掉落更多战利品", "人才下沉", "确认"]
    ]
    assert analyzer._classify_state(env_dets, dummy) == ScreenState.INVESTMENT_ENV


def test_fast8_vs_slow_roll_leveling_and_rolling_tempo() -> None:
    bundle = ConfigBundle()
    empty_shop = [ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)]

    # 1. fast_8 (silverwolf_elation) in Plane 2 (2-4) at Lv.7, HP=100, Gold=56 -> MUST push EXP toward Lv.8 above 50G!
    sw_engine = StrategyEngine(bundle.settings, make_silverwolf_team(), bundle.recipes)
    p2_fast8 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=4,
        hp=100,
        gold=56,
        level=7,
        exp_current=16,
        exp_needed=52,
        shop_slots=empty_shop,
    )
    d_p2 = sw_engine.plan_prep_turn(p2_fast8)
    assert d_p2.should_level_up is True
    assert d_p2.should_refresh is False

    # 2. fast_8 in Plane 3 early (3-1) still Lv.7, HP=100, Gold=34 -> MUST push EXP toward Lv.8 (keep 20G), NOT D-roll at Lv.7!
    p3_fast8 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=1,
        hp=100,
        gold=34,
        level=7,
        exp_current=18,
        exp_needed=52,
        shop_slots=empty_shop,
    )
    d_p3 = sw_engine.plan_prep_turn(p3_fast8)
    assert d_p3.should_level_up is True
    assert d_p3.should_refresh is False

    # 3. roll_6 (firefly_break) in Plane 2 (2-3) at Lv.6, HP=90, Gold=56 -> slow-roll above 50G at Lv.6 (do NOT rush Lv.8!)
    ff_engine = StrategyEngine(bundle.settings, make_firefly_team(), bundle.recipes)
    p2_roll6 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=3,
        hp=90,
        gold=56,
        level=6,
        exp_current=8,
        exp_needed=36,
        shop_slots=empty_shop,
    )
    d_ff = ff_engine.plan_prep_turn(p2_roll6)
    assert d_ff.should_refresh is True
    assert d_ff.should_level_up is False


def test_equipment_box_universal_scoring_and_privilege_bonus() -> None:
    bundle = ConfigBundle()
    engine = StrategyEngine(bundle.settings, make_silverwolf_team(), bundle.recipes)

    cards = [
        ChoiceCardInfo(index=0, title="很硬的甲", full_text="很硬的甲", center_px=(480, 210)),
        ChoiceCardInfo(index=1, title="热血沸腾拳", full_text="热血沸腾拳", center_px=(720, 210)),
        ChoiceCardInfo(index=2, title="光能盾牌", full_text="光能盾牌", center_px=(960, 210)),
    ]
    scored = engine.score_choice_cards(ScreenState.EQUIPMENT_BOX, cards)
    assert scored[0][0] == 1  # 热血沸腾拳 beats tank items with non-zero score
    assert scored[0][1] >= 70.0

    priv_cards = [
        ChoiceCardInfo(index=0, title="热血沸腾拳", full_text="热血沸腾拳", center_px=(480, 210)),
        ChoiceCardInfo(index=1, title="永动机•特权", full_text="永动机•特权", center_px=(720, 210)),
    ]
    best_priv, _ = engine.choose_best_card(ScreenState.EQUIPMENT_BOX, priv_cards)
    assert best_priv == 1


def test_bench_sell_protection_for_star_tier_and_pairs() -> None:
    bundle = ConfigBundle()
    engine = StrategyEngine(bundle.settings, make_silverwolf_team(), bundle.recipes)

    single_1star = engine.unit_sell_priority("绯英", cost_tier=2, star_tier=1, is_pair=False)
    pair_1star = engine.unit_sell_priority("绯英", cost_tier=2, star_tier=1, is_pair=True)
    unit_2star = engine.unit_sell_priority("绯英", cost_tier=2, star_tier=2, is_pair=False)
    filler_1star = engine.unit_sell_priority(None, cost_tier=1, star_tier=1, is_pair=False)

    assert filler_1star > single_1star > pair_1star > unit_2star


def test_free_refresh_detection_handles_free_lunch_without_false_interest_badge() -> None:
    from cw_auto.models import TextDetection
    from cw_auto.vision import VisionAnalyzer

    bundle = ConfigBundle()
    analyzer = VisionAnalyzer(bundle.settings, bundle.layout, make_silverwolf_team(), bundle.recipes)

    # Open shop with "刷新0" near refresh button -> detected as free refresh
    snap_open = GameSnapshot(shop_is_open=True, action_buttons={"refresh_shop": (1347, 407)})
    analyzer._parse_free_refreshes(
        snap_open,
        [TextDetection(text="刷新0", confidence=0.99, bbox_px=(1310, 390, 1385, 425))],
    )
    assert snap_open.free_refreshes == 1

    # Open shop with normal "刷新 2" -> NOT free
    snap_paid = GameSnapshot(shop_is_open=True, action_buttons={"refresh_shop": (1347, 407)})
    analyzer._parse_free_refreshes(
        snap_paid,
        [TextDetection(text="刷新 2", confidence=0.99, bbox_px=(1310, 390, 1385, 425))],
    )
    assert snap_paid.free_refreshes == 0

    # Closed shop showing "+5" interest badge in bottom-right -> NOT free
    snap_closed = GameSnapshot(shop_is_open=False)
    analyzer._parse_free_refreshes(
        snap_closed,
        [TextDetection(text="5", confidence=0.99, bbox_px=(1350, 710, 1380, 735))],
    )
    assert snap_closed.free_refreshes == 0


def test_official_recommended_equipment_matching() -> None:
    bundle = ConfigBundle()
    engine = StrategyEngine(bundle.settings, make_silverwolf_team(), bundle.recipes)

    # Tank basic component (量产型装甲) -> goes to 砂金·戏浪 (official tank build), NOT 银狼lv999!
    assert engine.unit_equip_priority("砂金·戏浪", 4, item_name="量产型装甲") > engine.unit_equip_priority(
        "银狼lv999", 4, item_name="量产型装甲"
    )
    # Energy component (光能电池 -> 永动机) -> goes to 星神★阿哈, NOT 砂金·戏浪!
    assert engine.unit_equip_priority("星神★阿哈", 5, item_name="光能电池") > engine.unit_equip_priority(
        "砂金·戏浪", 4, item_name="光能电池"
    )
    # Crit/DPS item (高周波电锯) -> goes to 银狼lv999!
    assert engine.unit_equip_priority("银狼lv999", 4, item_name="高周波电锯") > engine.unit_equip_priority(
        "砂金·戏浪", 4, item_name="高周波电锯"
    )
    assert StrategyEngine.extract_item_name_from_texts(["装备详情", "高周波电锯", "幸运一击率提高"]) == "高周波电锯"
    assert StrategyEngine.extract_item_name_from_texts(["专属改件", "数据拷贝仪 LV.2"]) == "数据拷贝仪"







