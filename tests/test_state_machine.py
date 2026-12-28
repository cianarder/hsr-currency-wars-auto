from __future__ import annotations

from typing import List, Tuple

import numpy as np

from cw_auto.actions import GameActionController
from cw_auto.config_loader import ConfigBundle
from cw_auto.models import ChoiceCardInfo, GameSnapshot, ScreenState, ShopSlotInfo, TextDetection
from cw_auto.runner import CurrencyWarsRunner
from cw_auto.vision import VisionAnalyzer
from fixtures import make_silverwolf_team


class FakeClient:
    """In-memory mock client that records clicks, drags, and keys without touching Win32."""

    def __init__(self) -> None:
        self.dry_run = True
        self.events: List[Tuple[str, object]] = []

    def click(self, cx: int, cy: int, label: str = "") -> None:
        self.events.append(("click", (cx, cy, label)))

    def drag(self, src: Tuple[int, int], dst: Tuple[int, int], label: str = "", **_kw: object) -> None:
        self.events.append(("drag", (src, dst, label)))

    def press_key(self, key_name: str, label: str = "") -> None:
        self.events.append(("key", (key_name, label)))


def test_full_fsm_run_simulation_plus3_rank() -> None:
    bundle = ConfigBundle()
    bundle.settings.runtime.max_runs = 1
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(
        bundle=bundle,
        team=make_silverwolf_team(),
        client=fake_client,  # type: ignore[arg-type]
        actions=actions,
    )

    # 1. Lobby -> Start
    runner.handle_snapshot(
        GameSnapshot(state=ScreenState.LOBBY, action_buttons={"start_game": (1300, 780)})
    )
    assert runner.stats.runs_started == 1

    # 2. Encounter Intro -> Confirm
    runner.handle_snapshot(
        GameSnapshot(state=ScreenState.ENCOUNTER_INTRO, action_buttons={"confirm": (800, 760)})
    )

    # 3. Investment Environment 3-choice -> picks 长线利好
    runner.handle_snapshot(
        GameSnapshot(
            state=ScreenState.INVESTMENT_ENV,
            choice_cards=[
                ChoiceCardInfo(index=0, title="普通环境", full_text="无", center_px=(360, 440)),
                ChoiceCardInfo(index=1, title="长线利好", full_text="刷新返金币", center_px=(800, 440)),
                ChoiceCardInfo(index=2, title="未知环境", full_text="无", center_px=(1240, 440)),
            ],
            action_buttons={"confirm": (800, 760)},
        )
    )
    assert any(ev[0] == "click" and ev[1][0] == 800 and ev[1][1] == 440 for ev in fake_client.events)

    # 4. Prep phase: buys 银狼lv999, then next tick enters battle
    runner.handle_snapshot(
        GameSnapshot(
            state=ScreenState.PREP_PHASE,
            plane=1,
            node=2,
            stage_text="1-2",
            hp=100,
            gold=12,
            level=4,
            shop_slots=[
                ShopSlotInfo(index=0, raw_text="银狼lv999", matched_unit="银狼lv999", cost=3, center_px=(420, 780)),
                ShopSlotInfo(index=1, is_empty=True),
                ShopSlotInfo(index=2, is_empty=True),
                ShopSlotInfo(index=3, is_empty=True),
                ShopSlotInfo(index=4, is_empty=True),
            ],
            action_buttons={"start_battle": (1440, 790)},
        )
    )
    assert any(ev[0] == "click" and "银狼lv999" in ev[1][2] for ev in fake_client.events)

    # 5. Battle -> sends auto-battle key once after 6 consecutive unlit frames; once confirmed active, NEVER toggles V again!
    for _ in range(7):
        runner.handle_snapshot(GameSnapshot(state=ScreenState.BATTLE, stage_text="1-2", auto_battle_active=False))
    auto_keys = [ev for ev in fake_client.events if ev[0] == "key" and ev[1][0] == "v"]
    assert len(auto_keys) == 1
    # Confirm lit once, move to a brand new node (1-3), then simulate 8 bright-ult frames -> MUST NOT press V again!
    runner.handle_snapshot(GameSnapshot(state=ScreenState.BATTLE, stage_text="1-2", auto_battle_active=True))
    runner.handle_snapshot(GameSnapshot(state=ScreenState.PREP_PHASE, stage_text="1-3", hp=100, gold=20))
    for _ in range(8):
        runner.handle_snapshot(GameSnapshot(state=ScreenState.BATTLE, stage_text="1-3", auto_battle_active=False))
    auto_keys_after = [ev for ev in fake_client.events if ev[0] == "key" and ev[1][0] == "v"]
    assert len(auto_keys_after) == 1

    # 6. Protagonist Halo -> picks 银狼 core halo 枯海行者
    runner.handle_snapshot(
        GameSnapshot(
            state=ScreenState.PROTAGONIST_HALO,
            choice_cards=[
                ChoiceCardInfo(index=0, title="普通光环", full_text="普通", center_px=(360, 440)),
                ChoiceCardInfo(index=1, title="杂项光环", full_text="杂项", center_px=(800, 440)),
                ChoiceCardInfo(index=2, title="枯海行者", full_text="银狼核心强化", center_px=(1240, 440)),
            ],
            action_buttons={"confirm": (800, 760)},
        )
    )
    assert any(ev[0] == "click" and ev[1][0] == 1240 and ev[1][1] == 440 for ev in fake_client.events)

    # 7. Settlement with HP=85 (>=70) -> records +3 rank run and stops at max_runs=1
    runner.handle_snapshot(
        GameSnapshot(
            state=ScreenState.SETTLEMENT,
            hp=85,
            action_buttons={"back_lobby": (800, 760)},
            raw_texts=[TextDetection(text="挑战成功", confidence=0.99, bbox_px=(700, 200, 900, 260))],
        )
    )
    assert runner.stats.runs_completed == 1
    assert runner.stats.runs_plus3 == 1
    assert runner.safety.stop_event.is_set()


def test_vision_analyzer_parses_synthetic_1600x900_detections() -> None:
    bundle = ConfigBundle()
    vision = VisionAnalyzer(None, bundle.layout, make_silverwolf_team(), bundle.recipes)  # type: ignore[arg-type]
    blank = np.zeros((900, 1600, 3), dtype=np.uint8)

    dets = [
        TextDetection("2-4", 0.99, (368, 9, 416, 39)),
        TextDetection("88", 0.99, (1193, 48, 1229, 76)),
        TextDetection("54", 0.99, (1350, 760, 1390, 785)),
        TextDetection("Lv.7", 0.99, (214, 781, 280, 828)),
        TextDetection("23/52", 0.99, (220, 825, 275, 850)),
        TextDetection("16/7", 0.99, (740, 195, 840, 240)),
        TextDetection("刷新", 0.99, (1320, 395, 1390, 425)),
        TextDetection("出战", 0.99, (1487, 656, 1543, 689)),
        TextDetection("银狼 lv999", 0.98, (350, 190, 470, 230)),
        TextDetection("3", 0.98, (475, 225, 495, 250)),
    ]
    snap = vision.analyze_from_detections(blank, dets)
    assert snap.state == ScreenState.PREP_PHASE
    assert snap.shop_is_open is True
    assert snap.stage_text == "2-4"
    assert snap.plane == 2 and snap.node == 4
    assert snap.hp == 88
    assert snap.gold == 54
    assert snap.level == 7 and snap.pop_current == 6 and snap.pop_max == 7
    assert snap.exp_current == 23 and snap.exp_needed == 52 and snap.gold_to_next_level == 32
    assert snap.shop_slots[0].matched_unit == "银狼lv999"
    assert "start_battle" in snap.action_buttons


def test_real_difficulty_select_screen_clicks_kaishi_duiju() -> None:
    """Regression test from real 1600x900 screenshot: must click '开始对局', never '标准博弈'."""
    bundle = ConfigBundle()
    vision = VisionAnalyzer(None, bundle.layout, make_silverwolf_team(), bundle.recipes)  # type: ignore[arg-type]
    blank = np.zeros((900, 1600, 3), dtype=np.uint8)

    dets = [
        TextDetection("当前职级难度效果 *效果叠加生效中", 1.00, (626, 258, 914, 278)),
        TextDetection("敌人难度+1", 1.00, (629, 335, 736, 360)),
        TextDetection("标准博弈", 0.85, (68, 725, 172, 749)),
        TextDetection("2700", 1.00, (74, 793, 143, 818)),
        TextDetection("晋升点", 0.90, (85, 821, 147, 849)),
        TextDetection("积分", 0.90, (242, 823, 285, 849)),
        TextDetection("开始对局", 1.00, (1367, 792, 1453, 819)),
    ]
    snap = vision.analyze_from_detections(blank, dets)
    assert snap.state == ScreenState.DIFFICULTY_SELECT
    assert snap.action_buttons["confirm_start"] == (1410, 805)

    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(
        bundle=bundle,
        team=make_silverwolf_team(),
        client=fake_client,  # type: ignore[arg-type]
        actions=actions,
    )
    runner.handle_snapshot(snap)
    assert any(ev[0] == "click" and ev[1][0] == 1410 and ev[1][1] == 805 for ev in fake_client.events)

    # If "返回最高职级" button is visible, MUST click it BEFORE clicking "开始对局"!
    fake_client.events.clear()
    dets_lower = dets + [TextDetection("返回最高职级", 1.00, (1100, 790, 1240, 820))]
    snap_lower = vision.analyze_from_detections(blank, dets_lower)
    assert snap_lower.action_buttons["return_max_rank"] == (1170, 805)
    msg_lower = runner.handle_snapshot(snap_lower)
    assert "返回最高职级" in msg_lower
    assert fake_client.events == [("click", (1170, 805, "点击返回最高职级"))]


def test_real_main_hub_clicks_start_currency_wars_not_battle() -> None:
    """Regression test from real 1600x900 main hub: must classify as LOBBY and click '开始「货币战争」'."""
    bundle = ConfigBundle()
    vision = VisionAnalyzer(None, bundle.layout, make_silverwolf_team(), bundle.recipes)  # type: ignore[arg-type]
    # Simulate bright white X button in top-right corner (which previously false-triggered BATTLE!)
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    frame[30:70, 1520:1570] = 255

    dets = [
        TextDetection("货币战争", 0.99, (44, 70, 132, 100)),
        TextDetection("入画奇航", 0.99, (48, 97, 209, 139)),
        TextDetection("晋升等级", 0.99, (1286, 236, 1372, 263)),
        TextDetection("羁绊链路", 0.99, (1476, 359, 1561, 386)),
        TextDetection("预期收益", 0.99, (1476, 461, 1563, 488)),
        TextDetection("开始「货币战争」", 0.99, (1221, 793, 1422, 826)),
    ]
    snap = vision.analyze_from_detections(frame, dets)
    assert snap.state == ScreenState.LOBBY
    assert snap.action_buttons["start_game"] == (1321, 809)


def test_real_mode_select_screen_clicks_jinru_biaozhun_boyi() -> None:
    """Regression test from real frame_00002_UNKNOWN.png: must click '进入标准博弈'."""
    bundle = ConfigBundle()
    vision = VisionAnalyzer(None, bundle.layout, make_silverwolf_team(), bundle.recipes)  # type: ignore[arg-type]
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("标准博弈", 0.99, (70, 180, 175, 210)),
        TextDetection("超频博弈", 0.99, (70, 330, 175, 360)),
        TextDetection("通关可获得积分", 0.99, (500, 385, 640, 410)),
        TextDetection("进入标准博弈", 0.99, (1295, 790, 1420, 815)),
    ]
    snap = vision.analyze_from_detections(frame, dets)
    assert snap.state == ScreenState.DIFFICULTY_SELECT
    assert snap.action_buttons["confirm_start"] == (1357, 802)


def test_real_encounter_choice_node_picks_safe_left_option() -> None:
    """Regression test from real 1-7 frame_00054_UNKNOWN.png: must pick '遭遇其一' and click '选择'."""
    bundle = ConfigBundle()
    vision = VisionAnalyzer(None, bundle.layout, make_silverwolf_team(), bundle.recipes)  # type: ignore[arg-type]
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("遭遇节点", 0.90, (747, 66, 851, 97)),
        TextDetection("遭遇其一", 0.98, (505, 309, 607, 341)),
        TextDetection("遭遇其三", 0.98, (992, 309, 1095, 341)),
        TextDetection("奖励预览", 1.00, (517, 473, 596, 497)),
        TextDetection("随机4费角色", 1.00, (1001, 525, 1109, 555)),
        TextDetection("选择", 1.00, (774, 734, 827, 767)),
    ]
    snap = vision.analyze_from_detections(frame, dets)
    assert snap.state == ScreenState.ENCOUNTER_CHOICE
    assert snap.action_buttons["confirm"] == (800, 750)
    assert len(snap.choice_cards) == 2
    assert snap.choice_cards[0].title == "遭遇其一"


def test_real_protagonist_halo_modal_and_prep_button() -> None:
    """Regression test from real 1-9 frames: '选择主角' on prep stays PREP_PHASE; modal parses 2 halo cards."""
    bundle = ConfigBundle()
    vision = VisionAnalyzer(None, bundle.layout, make_silverwolf_team(), bundle.recipes)  # type: ignore[arg-type]
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)

    # 1. Prep phase with "选择主角" button instead of "出战"
    prep_dets = [
        TextDetection("备战阶段", 1.0, (202, 47, 278, 71)),
        TextDetection("1-9", 1.0, (216, 76, 263, 106)),
        TextDetection("购买经验", 1.0, (206, 708, 291, 732)),
        TextDetection("选择主角", 1.0, (1470, 610, 1560, 645)),
    ]
    s_prep = vision.analyze_from_detections(frame, prep_dets)
    assert s_prep.state == ScreenState.PREP_PHASE
    assert "start_battle" in s_prep.action_buttons

    # 2. Protagonist Halo modal with Left ("自我拷贝") and Right ("普攻精英") cards
    halo_dets = [
        TextDetection("选择一个角色获得主角光环", 1.0, (678, 62, 921, 85)),
        TextDetection("自我拷贝", 0.99, (304, 350, 398, 377)),
        TextDetection("普攻精英", 1.0, (1203, 347, 1299, 378)),
        TextDetection("尚未选择主角角色和光环", 1.0, (690, 730, 910, 760)),
        TextDetection("确认", 1.0, (785, 780, 835, 810)),
    ]
    s_halo = vision.analyze_from_detections(frame, halo_dets)
    assert s_halo.state == ScreenState.PROTAGONIST_HALO
    assert len(s_halo.choice_cards) == 2
    assert s_halo.choice_cards[0].title == "自我拷贝"
    assert s_halo.choice_cards[1].title == "普攻精英"
    assert s_halo.action_buttons["confirm"] == (810, 795)


def test_real_equipment_box_picks_top_row_item() -> None:
    """Regression test from real 1-9 Equipment Box popup: must parse 4 top-row cards and pick 轮滑鞋."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    vision = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("简易武装箱", 1.0, (804, 38, 909, 65)),
        TextDetection("请选择1个", 1.0, (813, 71, 901, 95)),
        TextDetection("和平手枪", 1.0, (451, 267, 537, 294)),
        TextDetection("以太钻头", 1.0, (695, 267, 778, 294)),
        TextDetection("轮滑鞋", 1.0, (946, 267, 1011, 292)),
        TextDetection("量产型装甲", 1.0, (1171, 268, 1271, 292)),
    ]
    snap = vision.analyze_from_detections(frame, dets)
    assert snap.state == ScreenState.EQUIPMENT_BOX
    assert len(snap.choice_cards) == 4
    assert [c.title for c in snap.choice_cards] == ["和平手枪", "以太钻头", "轮滑鞋", "量产型装甲"]


def test_real_tea_break_hub_and_wolf_commission() -> None:
    """Regression test from real 2-6 Tea Break frames: hub picks 享用茶歇(摇一摇), wolf dialogue picks 三星阵容."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    vision = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)

    # 1. Tea Break Hub (frame_00005_TEA_BREAK)
    hub_dets = [
        TextDetection("2-6", 0.99, (715, 37, 778, 69)),
        TextDetection("返回备战界面", 1.0, (1430, 43, 1554, 67)),
        TextDetection("幕后茶歇", 0.91, (754, 122, 849, 153)),
        TextDetection("狼的诱惑", 1.0, (276, 525, 369, 553)),
        TextDetection("享用茶歇", 1.0, (1233, 525, 1324, 553)),
        TextDetection("来杯好茶摇一摇～", 0.95, (1202, 584, 1355, 607)),
        TextDetection("不死狼似乎有些委托想和你聊聊", 1.0, (182, 597, 462, 620)),
        TextDetection("回复20小队生命值", 1.0, (1203, 642, 1354, 665)),
        TextDetection("聊一聊", 0.96, (291, 684, 351, 709)),
        TextDetection("摇一摇", 1.0, (1249, 685, 1309, 710)),
    ]
    s_hub = vision.analyze_from_detections(frame, hub_dets)
    assert s_hub.state == ScreenState.TEA_BREAK
    assert len(s_hub.choice_cards) == 2
    assert s_hub.choice_cards[1].title == "享用茶歇"
    assert s_hub.choice_cards[1].center_px == (1279, 697)
    runner.handle_snapshot(s_hub)
    assert any(ev[0] == "click" and ev[1][0] == 1279 and ev[1][1] == 697 for ev in fake_client.events)

    # 2. Wolf Commission Dialogue (frame_00009_UNKNOWN)
    fake_client.events.clear()
    wolf_dets = [
        TextDetection("2-6", 1.0, (727, 38, 777, 68)),
        TextDetection("返回备战界面", 1.0, (1430, 43, 1554, 67)),
        TextDetection("狼的诱惑", 1.0, (753, 123, 848, 151)),
        TextDetection("跌跌撞撞II", 0.92, (957, 375, 1056, 399)),
        TextDetection("委托内容：累计不完美通关3次。委托奖励：", 1.0, (957, 422, 1345, 445)),
        TextDetection("完美投影仪", 1.0, (957, 446, 1060, 470)),
        TextDetection("三星阵容", 0.99, (956, 507, 1045, 538)),
        TextDetection("委托内容：登场2名3星角色。委托奖励：金币", 1.0, (956, 556, 1369, 583)),
        TextDetection("x30", 0.83, (956, 584, 997, 606)),
        TextDetection("不死狼", 1.0, (244, 634, 314, 666)),
        TextDetection("返回", 1.0, (955, 673, 1001, 699)),
    ]
    s_wolf = vision.analyze_from_detections(frame, wolf_dets)
    assert s_wolf.state == ScreenState.TEA_BREAK
    assert [c.title for c in s_wolf.choice_cards] == ["跌跌撞撞II", "三星阵容", "返回"]
    msg = runner.handle_snapshot(s_wolf)
    assert "三星阵容" in msg
    assert any(ev[0] == "click" and 500 <= ev[1][1] <= 610 for ev in fake_client.events)

    # 3. Tea Break Reward Hat ("领取茶歇奖励" + "开启")
    fake_client.events.clear()
    hat_dets = [
        TextDetection("2-6", 0.99, (713, 37, 778, 69)),
        TextDetection("返回备战界面", 1.0, (1430, 43, 1554, 67)),
        TextDetection("领取茶歇奖励", 1.0, (721, 150, 879, 180)),
        TextDetection("开启", 1.0, (776, 806, 824, 836)),
    ]
    s_hat = vision.analyze_from_detections(frame, hat_dets)
    assert s_hat.state == ScreenState.REWARD_DROP
    assert s_hat.action_buttons["confirm"] == (800, 821)
    runner.handle_snapshot(s_hat)
    assert any(ev[0] == "click" and ev[1][0] == 800 and ev[1][1] == 821 for ev in fake_client.events)


def test_real_challenge_ended_clicks_go_to_settlement() -> None:
    """Regression test from real 3-2 end-of-run screen: must click '前往结算'."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    vision = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("挑战结束", 0.92, (694, 164, 904, 218)),
        TextDetection("3-2X战斗", 0.91, (734, 223, 867, 254)),
        TextDetection("挑战进度", 1.0, (757, 310, 844, 338)),
        TextDetection("前往结算", 1.0, (758, 732, 843, 760)),
    ]
    snap = vision.analyze_from_detections(frame, dets)
    assert snap.state == ScreenState.REWARD_DROP
    assert snap.action_buttons["confirm"] == (800, 746)
    runner.handle_snapshot(snap)
    assert any(ev[0] == "click" and ev[1][0] == 800 and ev[1][1] == 746 for ev in fake_client.events)


def test_real_settlement_summary_clicks_next_page_not_halo() -> None:
    """Regression test from real settlement summary (frame_00006): must classify as SETTLEMENT even though it shows '主角光环'."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    vision = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("对局未完成", 1.0, (375, 153, 491, 180)),
        TextDetection("我的阵容", 1.0, (647, 318, 725, 343)),
        TextDetection("标准博弈", 0.93, (339, 387, 440, 414)),
        TextDetection("奖励信息", 1.0, (296, 441, 382, 468)),
        TextDetection("主角光环", 1.0, (648, 593, 726, 617)),
        TextDetection("晋升点", 1.0, (256, 652, 324, 683)),
        TextDetection("下一页", 1.0, (771, 737, 832, 762)),
    ]
    snap = vision.analyze_from_detections(frame, dets)
    assert snap.state == ScreenState.SETTLEMENT
    assert "back_lobby" not in snap.action_buttons  # Must NOT match top-left "对局未完成"!
    assert snap.action_buttons["confirm"] == (801, 749)
    runner.handle_snapshot(snap)
    assert runner.stats.runs_completed == 1
    assert any(ev[0] == "click" and ev[1][0] == 801 and ev[1][1] == 749 for ev in fake_client.events)
    # Calling again on the same settlement must NOT double-count runs_completed!
    runner.handle_snapshot(snap)
    assert runner.stats.runs_completed == 1

    # Page 2 (frame_00005): damage chart with "返回货币战争"
    fake_client.events.clear()
    page2_dets = [
        TextDetection("小队生命值", 1.0, (274, 160, 369, 184)),
        TextDetection("总经济", 1.0, (636, 158, 698, 186)),
        TextDetection("阵容价值", 0.99, (1000, 160, 1077, 184)),
        TextDetection("■伤害统计", 0.97, (1261, 210, 1343, 234)),
        TextDetection("返回货币战争", 1.0, (739, 738, 862, 762)),
    ]
    snap2 = vision.analyze_from_detections(frame, page2_dets)
    assert snap2.state == ScreenState.SETTLEMENT
    assert snap2.action_buttons["back_lobby"] == (800, 750)
    runner.handle_snapshot(snap2)
    assert any(ev[0] == "click" and ev[1][0] == 800 and ev[1][1] == 750 for ev in fake_client.events)


def test_smart_board_upgrade_wrench_equip_sell_and_halo() -> None:
    """Verify strategic upgrades: wrench filler -> swap core -> carry-focused equip -> smart sell -> carry halo."""
    from cw_auto.portrait_bank import PortraitBank

    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. PortraitBank exact learn + match check
    bank = PortraitBank()
    sw_patch = np.zeros((64, 64, 3), dtype=np.uint8)
    sw_patch[10:50, 15:45] = (220, 120, 180)
    aha_patch = np.zeros((64, 64, 3), dtype=np.uint8)
    aha_patch[15:55, 10:50] = (60, 180, 240)
    bank.learn("银狼lv999", sw_patch)
    bank.learn("星神★阿哈", aha_patch)
    m = bank.match(aha_patch)
    assert m is not None and m[0] == "星神★阿哈"

    # 2. Board full (4/4 front): filler on front[1] has 2 items while 星神★阿哈 sits on bench[7]
    # Tick 1 must WRENCH front[1] first before swapping!
    snap_swap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=5,
        stage_text="2-5",
        hp=85,
        gold=50,
        level=7,
        pop_current=7,
        pop_max=7,
        occupied_frontline_slots=[0, 1, 2, 3],
        frontline_unit_roles={0: "front", 1: "front", 2: "front", 3: "front"},
        frontline_unit_names={0: "银狼lv999", 2: "砂金·戏浪", 3: "花火"},  # front[1] is unknown filler!
        frontline_unit_costs={0: 4, 1: 1, 2: 3, 3: 2},
        frontline_item_counts={0: 1, 1: 2, 2: 0, 3: 0},
        occupied_bench_slots=[7],
        bench_unit_roles={7: "front"},
        bench_unit_names={7: "星神★阿哈"},
        bench_unit_costs={7: 5},
    )
    msg1 = runner.handle_snapshot(snap_swap)
    assert "扳手" in msg1
    assert any(ev[0] == "drag" and "拆装扳手" in ev[1][2] for ev in fake_client.events)

    # Tick 2 (after wrench stripped front[1] -> item_counts[1] = 0): swaps 星神★阿哈 into front[1]!
    fake_client.events.clear()
    snap_swap.frontline_item_counts[1] = 0
    msg2 = runner.handle_snapshot(snap_swap)
    assert "换阵" in msg2 and "星神★阿哈" in msg2
    assert any(ev[0] == "drag" and "备战席[7]" in ev[1][2] for ev in fake_client.events)

    # 3. Carry-focused equipping: with 银狼lv999 on front[2] & filler on front[0],
    #    tick 1 aligns #1 Late Main Carry 银狼lv999 straight to front[0], tick 2 equips her!
    fake_client.events.clear()
    snap_equip = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=6,
        stage_text="2-6",
        hp=85,
        gold=50,
        level=7,
        pop_current=7,
        pop_max=7,
        occupied_frontline_slots=[0, 1, 2],
        frontline_unit_roles={0: "front", 1: "front", 2: "front"},
        frontline_unit_names={2: "银狼lv999"},  # front[0], front[1] are fillers; front[2] is #1 Carry!
        frontline_unit_costs={0: 1, 1: 1, 2: 4},
        frontline_item_counts={0: 0, 1: 0, 2: 0},
        has_unequipped_item_slot0=True,
    )
    msg_align = runner.handle_snapshot(snap_equip)
    assert "备战主C归位" in msg_align and "银狼lv999" in msg_align
    fake_client.events.clear()
    snap_equip.frontline_unit_names = {0: "银狼lv999"}
    snap_equip.frontline_unit_costs = {0: 4, 1: 1, 2: 1}
    msg_eq = runner.handle_snapshot(snap_equip)
    assert "银狼lv999" in msg_eq
    assert any(ev[0] == "drag" and "前排[0]" in ev[1][2] for ev in fake_client.events)

    # 4. Protagonist Halo selects front[2] (银狼lv999) instead of front[0] (filler)!
    fake_client.events.clear()
    snap_halo = GameSnapshot(
        state=ScreenState.PROTAGONIST_HALO,
        raw_texts=[
            TextDetection("尚未选择主角角色和光环", 1.0, (690, 730, 910, 760)),
            TextDetection("确认", 1.0, (785, 780, 835, 810)),
        ],
        choice_cards=[
            ChoiceCardInfo(index=0, title="枯海行者", full_text="银狼核心", center_px=(340, 420)),
            ChoiceCardInfo(index=1, title="普通光环", full_text="杂项", center_px=(1260, 420)),
        ],
        action_buttons={"confirm": (810, 795)},
    )
    runner.handle_snapshot(snap_halo)
    assert any(ev[0] == "drag" and "银狼lv999" in ev[1][2] for ev in fake_client.events)

    # 5. Proactive bench filler sell protects 银狼lv999 & sells off-team filler when bench >= 7/9!
    fake_client.events.clear()
    snap_sell = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=6,
        stage_text="2-6",
        hp=85,
        gold=48,
        level=7,
        pop_current=7,
        pop_max=7,
        occupied_bench_slots=[0, 1, 2, 3, 4, 5, 6],
        bench_unit_names={0: "银狼lv999", 1: "星神★阿哈", 2: "花火", 3: "火花", 4: "真珠", 5: "爻光"},  # slot 6 = filler!
        bench_unit_costs={0: 4, 1: 5, 2: 2, 3: 2, 4: 2, 5: 3, 6: 1},
    )
    msg_sell = runner.handle_snapshot(snap_sell)
    assert "打工牌[6]" in msg_sell
    assert any(ev[0] == "drag" and "杂牌[6]" in ev[1][2] for ev in fake_client.events)


def test_real_prismatic_strategy_bangyang_not_settlement() -> None:
    """Regression test from real 2-2 frame_00040: '伤害统计' inside 榜样的力量·彩 must stay INVESTMENT_STRATEGY and pick slot 0!"""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    vision = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("返回备战界面", 1.0, (1430, 37, 1553, 61)),
        TextDetection("请选择投资策略", 1.0, (716, 70, 886, 97)),
        TextDetection("榜样的力量·彩", 0.95, (311, 395, 457, 422)),
        TextDetection("战斗中，伤害统计排名第一的", 1.0, (244, 435, 507, 458)),
        TextDetection("队员成为【榜样】，前/后台强", 0.99, (244, 460, 515, 483)),
        TextDetection("度提高70%。其他队员施放攻", 1.0, (244, 485, 509, 508)),
        TextDetection("【榜样】累计伤害1%的真实伤", 1.0, (252, 535, 515, 558)),
        TextDetection("万箭齐发", 1.0, (754, 395, 847, 423)),
        TextDetection("等同于1,600%基础伤害的风属", 0.99, (658, 507, 934, 536)),
        TextDetection("中坚接力", 1.0, (1171, 395, 1261, 423)),
        TextDetection("立即随机获得1个3费角色。进", 1.0, (1076, 436, 1343, 459)),
        TextDetection("入新节点时，再随机获得1个3", 1.0, (1075, 458, 1344, 485)),
        TextDetection("刷新次数1", 1.0, (349, 700, 446, 727)),
        TextDetection("刷新次数1", 1.0, (766, 700, 862, 727)),
        TextDetection("刷新次数1", 1.0, (1181, 700, 1278, 727)),
        TextDetection("确认", 1.0, (792, 808, 839, 834)),
    ]
    snap = vision.analyze_from_detections(frame, dets)
    assert snap.state == ScreenState.INVESTMENT_STRATEGY
    assert snap.halo_refreshes_left == 3
    msg = runner.handle_snapshot(snap)
    assert "榜样的力量" in msg
    assert any(ev[0] == "click" and ev[1][0] == 815 and ev[1][1] == 821 for ev in fake_client.events)


def test_supply_draft_scans_equipment_tooltips_and_interest_bracket_sell() -> None:
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. SUPPLY_DRAFT where icons have no printed item text yet -> scans slot 0, then slot 1 (revealing 欢愉星徽), then picks slot 1!
    cards = [
        ChoiceCardInfo(index=0, title="花火", full_text="花火", center_px=(300, 450)),
        ChoiceCardInfo(index=1, title="无关角色", full_text="无关角色", center_px=(700, 450)),
    ]
    base_buttons = {"confirm": (800, 825)}

    snap1 = GameSnapshot(state=ScreenState.SUPPLY_DRAFT, choice_cards=cards, action_buttons=base_buttons)
    msg1 = runner.handle_snapshot(snap1)
    assert "扫描槽位 1/2" in msg1
    assert fake_client.events[-1][1][:2] == (300, 450)  # Preview click ONLY, no confirm!

    # Frame after clicking slot 0: reveals plain 生命之花 -> scans slot 1 next
    snap2 = GameSnapshot(
        state=ScreenState.SUPPLY_DRAFT,
        choice_cards=cards,
        action_buttons=base_buttons,
        raw_texts=[TextDetection("已选择1/1", 1.0, (750, 780, 850, 800)), TextDetection("生命之花", 1.0, (1200, 400, 1300, 430))],
    )
    msg2 = runner.handle_snapshot(snap2)
    assert "扫描槽位 2/2" in msg2
    assert fake_client.events[-1][1][:2] == (700, 450)

    # Frame after clicking slot 1: reveals 欢愉星徽 -> commits to slot 1 and clicks confirm!
    snap3 = GameSnapshot(
        state=ScreenState.SUPPLY_DRAFT,
        choice_cards=cards,
        action_buttons=base_buttons,
        raw_texts=[TextDetection("已选择1/1", 1.0, (750, 780, 850, 800)), TextDetection("欢愉星徽", 1.0, (1200, 400, 1300, 430))],
    )
    msg3 = runner.handle_snapshot(snap3)
    assert "装备扫描完成" in msg3 and "槽位 2" in msg3
    assert any(ev[0] == "click" and ev[1][:2] == (800, 825) for ev in fake_client.events[-2:])

    # 2. Interest-bracket sell ("卖牌抠利息"): Gold=29 (<50 cap), board full, 1-cost 1★ filler on bench -> sells filler to hit 30G!
    fake_client.events.clear()
    snap_interest = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=5,
        stage_text="1-5",
        hp=95,
        gold=29,
        level=4,
        pop_current=4,
        pop_max=4,
        occupied_bench_slots=[0, 1],
        bench_unit_names={0: "花火"},  # slot 1 is 1-cost 1★ off-team filler
        bench_unit_costs={0: 2, 1: 1},
        bench_unit_stars={0: 1, 1: 1},
    )
    msg_int = runner.handle_snapshot(snap_interest)
    assert "卖牌抠利息(29G→30G)" in msg_int
    assert "打工牌[1]" in msg_int


def test_equip_inspect_once_then_drag_never_loops_after_item_shift() -> None:
    """Regression test for Pass #10: after item[0] shifts to a new item, inspect runs ONCE then drags immediately."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # Frame A: item A in equip_slot[0] (bright pattern 1)
    frame_a = np.zeros((900, 1600, 3), dtype=np.uint8)
    frame_a[180:240, 1500:1570] = (50, 200, 220)
    # Frame B: item B shifted into equip_slot[0] (distinct bright pattern 2)
    frame_b = np.zeros((900, 1600, 3), dtype=np.uint8)
    frame_b[180:240, 1500:1570] = (230, 160, 40)

    def _make_snap(item_text: str) -> GameSnapshot:
        return GameSnapshot(
            state=ScreenState.PREP_PHASE,
            plane=1,
            node=9,
            stage_text="1-9",
            hp=90,
            gold=50,
            level=6,
            pop_current=1,
            pop_max=6,
            occupied_frontline_slots=[0],
            frontline_unit_names={0: "银狼lv999"},
            frontline_unit_costs={0: 4},
            occupied_equip_slots=[0],
            has_unequipped_item_slot0=True,
            raw_texts=[TextDetection(item_text, 1.0, (1180, 130, 1320, 160))],
        )

    # 1. Inspect item A once -> drag item A
    runner._last_frame = frame_a
    assert "备战识装" in runner.handle_snapshot(_make_snap(""))
    assert "备战穿装" in runner.handle_snapshot(_make_snap("幸运星"))

    # 2. Item B shifts into slot 0 -> inspect item B ONCE -> MUST drag item B on the very next frame (no loop!)
    runner._last_frame = frame_b
    assert "备战识装" in runner.handle_snapshot(_make_snap(""))
    msg_drag_b = runner.handle_snapshot(_make_snap("折叠小刀"))
    assert "备战穿装" in msg_drag_b and "折叠小刀" in msg_drag_b


def test_equip_skips_full_3_of_3_heroes_for_advanced_items() -> None:
    """When frontline carries already hold 3/3 items, advanced items go directly to open-slot units without trying full heroes."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    snap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=4,
        stage_text="3-4",
        hp=100,
        gold=20,
        level=8,
        pop_current=3,
        pop_max=8,
        occupied_frontline_slots=[0, 1],
        frontline_unit_names={0: "银狼lv999", 1: "星神★阿哈"},
        frontline_unit_costs={0: 4, 1: 5},
        frontline_item_counts={0: 3, 1: 3},  # Both frontline carries are 3/3 FULL!
        occupied_backline_slots=[0],
        backline_unit_names={0: "绯英"},
        backline_unit_costs={0: 2},
        backline_item_counts={0: 0},  # Open slot!
        occupied_equip_slots=[0],
        has_unequipped_item_slot0=True,
        raw_texts=[TextDetection("武器大师", 1.0, (1180, 130, 1320, 160))],
    )
    msg = runner.handle_snapshot(snap)
    assert "备战穿装" in msg and "绯英" in msg
    assert "银狼lv999" not in msg and "星神★阿哈" not in msg


def test_two_frame_low_hp_guard_and_shop_gold_persistence() -> None:
    """Single-frame HP=9 glitch must NOT panic-roll; 2nd consecutive low-HP frame DOES; open-shop gold=None keeps rolling."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. Single-frame HP=9 glitch at startup (last_hp=None), Plane 1 Gold=40 -> MUST NOT panic roll!
    snap_glitch = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=9,
        stage_text="1-9",
        hp=9,
        gold=40,
        level=6,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)],
    )
    msg1 = runner.handle_snapshot(snap_glitch)
    assert "备战刷店" not in msg1  # Protected 50G interest against 1-frame HP=9 glitch!

    # 2. Second consecutive confirmed low-HP frame (HP=30) -> NOW panic roll triggers!
    snap_real_low = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=3,
        stage_text="2-3",
        hp=30,
        gold=40,
        level=7,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)],
    )
    msg2 = runner.handle_snapshot(snap_real_low)
    assert "备战刷店" in msg2

    # 3. Open-shop 1-frame gold=None on the SAME node right after a known Gold=30 frame -> preserves 30G and keeps rolling!
    runner._last_node_key = "3-5"
    runner._last_gold = 30
    snap_none_gold = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=5,
        stage_text="3-5",
        hp=90,
        gold=None,
        level=8,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)],
    )
    msg3 = runner.handle_snapshot(snap_none_gold)
    assert "备战刷店" in msg3 and "收起商店" not in msg3


def test_in_bag_multi_slot_synthesis_and_plane3_duplicator_use() -> None:
    """When bag holds 幸运星 + 折叠小刀, runner scans both and synthesizes 高周波电锯 in-bag; in Plane 3 uses 投影仪 on 银狼."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    frame[180:290, 1500:1570] = (120, 180, 210)
    runner._last_frame = frame

    def _bag_snap(tooltip_text: str) -> GameSnapshot:
        return GameSnapshot(
            state=ScreenState.PREP_PHASE,
            plane=2,
            node=5,
            stage_text="2-5",
            hp=100,
            gold=50,
            level=7,
            pop_current=1,
            pop_max=7,
            occupied_frontline_slots=[0],
            frontline_unit_names={0: "银狼lv999"},
            frontline_unit_costs={0: 4},
            occupied_equip_slots=[0, 1],
            has_unequipped_item_slot0=True,
            raw_texts=[TextDetection(tooltip_text, 1.0, (1180, 130, 1320, 160))] if tooltip_text else [],
        )

    assert "备战背包识装：检查槽位 [0]" in runner.handle_snapshot(_bag_snap(""))
    assert "备战背包识装：检查槽位 [1]" in runner.handle_snapshot(_bag_snap("幸运星"))
    msg_synth = runner.handle_snapshot(_bag_snap("折叠小刀"))
    assert "备战背包合装" in msg_synth and "高周波电锯" in msg_synth

    # Plane 3 smart duplicator usage: inspect consumable[0] -> 投影仪 -> drags onto 银狼lv999!
    fake_client.events.clear()
    snap_cons1 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=5,
        stage_text="3-5",
        hp=100,
        gold=20,
        level=8,
        pop_current=1,
        pop_max=8,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "银狼lv999"},
        frontline_unit_costs={0: 4},
        occupied_consumable_slots=[0],
    )
    assert "备战消耗品：位面3检查消耗品槽位[0]" in runner.handle_snapshot(snap_cons1)

    snap_cons2 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=5,
        stage_text="3-5",
        hp=100,
        gold=20,
        level=8,
        pop_current=1,
        pop_max=8,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "银狼lv999"},
        frontline_unit_costs={0: 4},
        occupied_consumable_slots=[0],
        raw_texts=[TextDetection("完美投影仪", 1.0, (1180, 130, 1340, 165))],
    )
    msg_dup = runner.handle_snapshot(snap_cons2)
    assert "复制主C「银狼lv999」" in msg_dup
    assert any(ev[0] == "drag" and "投影仪" in ev[1][2] for ev in fake_client.events)


def test_rank_up_promotion_modal_classified_as_reward_drop() -> None:
    bundle = ConfigBundle()
    vision = VisionAnalyzer(None, bundle.layout, make_silverwolf_team(), bundle.recipes)  # type: ignore[arg-type]
    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("恭喜晋升", 1.0, (700, 200, 900, 240)),
        TextDetection("新职级解锁 A6", 1.0, (680, 350, 920, 390)),
        TextDetection("点击任意位置继续", 1.0, (700, 800, 900, 830)),
    ]
    assert vision._classify_state(dets, dummy) == ScreenState.REWARD_DROP


def test_blocked_open_shop_dismisses_overlay_and_never_loops() -> None:
    """Regression test for Round 4 2-5 stall: if open_shop fails to open the shop 3x, dismiss overlay then start battle!"""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    snap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=5,
        stage_text="2-5",
        hp=69,
        gold=39,
        level=7,
        shop_is_open=False,
        action_buttons={"open_shop": (1353, 818), "start_battle": (1515, 625)},
    )
    # 1st attempt: initial open_shop
    assert "展开商店查看" in runner.handle_snapshot(snap)
    # 2nd attempt: dismisses lingering tooltip via blank click + retries open_shop
    assert "先展开商店准备刷新" in runner.handle_snapshot(snap)
    assert any("残留浮窗" in ev[1][2] for ev in fake_client.events if ev[0] == "click")
    # 3rd attempt: final retry
    assert "先展开商店准备刷新" in runner.handle_snapshot(snap)
    # 4th attempt: refuses to loop forever -> starts battle cleanly!
    msg4 = runner.handle_snapshot(snap)
    assert "直接出战" in msg4
    assert fake_client.events[-1][1][:2] == (1515, 625)


def test_hero_detail_card_without_xiangqing_still_classified_as_dialog_confirm() -> None:
    """Regression test: if OCR misses '详情' on a hero detail card (e.g. 千冶·刃), '出售' + '终结技' still enters DIALOG_CONFIRM."""
    bundle = ConfigBundle()
    vision = VisionAnalyzer(None, bundle.layout, make_silverwolf_team(), bundle.recipes)  # type: ignore[arg-type]
    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("备战阶段", 1.0, (357, 27, 428, 51)),
        TextDetection("2-5", 1.0, (368, 49, 415, 80)),
        TextDetection("千冶·刃", 1.0, (1240, 180, 1320, 210)),
        TextDetection("终结技", 1.0, (1255, 515, 1320, 543)),
        TextDetection("出售", 1.0, (1420, 760, 1480, 790)),
        TextDetection("购买经验", 1.0, (206, 708, 291, 732)),
        TextDetection("商店", 1.0, (1332, 807, 1373, 830)),
    ]
    assert vision._classify_state(dets, dummy) == ScreenState.DIALOG_CONFIRM


def test_trailblazer_shop_closed_and_stuck_start_battle_self_heals() -> None:
    """开拓商店 modal must classify as DIALOG_CONFIRM and close cleanly; 3x blocked start_battle presses ESC."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    vision = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    tb_dets = [
        TextDetection("备战阶段", 1.0, (357, 27, 428, 51)),
        TextDetection("2-5", 1.0, (368, 49, 415, 80)),
        TextDetection("开拓商店", 1.0, (700, 120, 860, 160)),
        TextDetection("出战", 1.0, (1487, 609, 1544, 642)),
        TextDetection("商店", 1.0, (1332, 807, 1373, 830)),
    ]
    snap_tb = vision.analyze_from_detections(dummy, tb_dets)
    assert snap_tb.state == ScreenState.DIALOG_CONFIRM
    msg_tb = runner.handle_snapshot(snap_tb)
    assert "开拓商店" in msg_tb
    assert fake_client.events[-1] == ("key", ("ESC", "按 ESC 关闭开拓商店"))

    # Also verify 3 consecutive blocked start_battle clicks self-heal with ESC
    fake_client.events.clear()
    snap_stuck = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=5,
        stage_text="2-5",
        hp=100,
        gold=39,
        level=7,
        shop_is_open=False,
        action_buttons={"start_battle": (1515, 625)},
    )
    runner._shop_checked_this_node = True
    assert "备战结束" in runner.handle_snapshot(snap_stuck)
    assert "备战结束" in runner.handle_snapshot(snap_stuck)
    msg_esc = runner.handle_snapshot(snap_stuck)
    assert "按 ESC 关闭遮挡弹窗" in msg_esc
    assert fake_client.events[-1] == ("key", ("ESC", "出战连点未响应，按 ESC 关闭遮挡弹窗"))


def test_silverwolf_wrench_never_loops_or_triggers_on_non_exclusive_boots() -> None:
    """Regression test:
    1. Known non-exclusive item (e.g. 反重力皮靴) with magenta pixels MUST NOT trigger wrench on 3/3-full 银狼lv999.
    2. Genuine Silver Wolf exclusive (数据拷贝仪) wrenches 3/3-full 银狼lv999 AT MOST ONCE per run (never across rounds).
    """
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # Magenta-heavy icon in equip_slot[0] (triggers magenta fallback ONLY if item_name is None)
    magenta_frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    magenta_frame[180:250, 1500:1570] = (220, 40, 220)  # Bright magenta BGR
    runner._last_frame = magenta_frame

    snap_boots = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=4,
        stage_text="3-4",
        hp=85,
        gold=20,
        level=8,
        pop_current=2,
        pop_max=8,
        occupied_frontline_slots=[0, 1],
        frontline_unit_names={0: "银狼lv999", 1: "星神★阿哈"},
        frontline_unit_costs={0: 4, 1: 5},
        frontline_item_counts={0: 3, 1: 1},
        occupied_equip_slots=[0],
        has_unequipped_item_slot0=True,
        raw_texts=[TextDetection("反重力皮靴", 1.0, (1180, 130, 1320, 160))],
    )
    # Frame 1 on 3-4 inspects bag[0]; Frame 2 acts using tooltip "反重力皮靴"
    assert "备战识装" in runner.handle_snapshot(snap_boots)
    msg_boots = runner.handle_snapshot(snap_boots)
    assert "备战拆装" not in msg_boots
    assert "备战穿装" in msg_boots and "星神★阿哈" in msg_boots

    # Genuine Silver Wolf exclusive on 3/3-full 银狼lv999: wrenches ONCE on 3-5, resets inspect state, NEVER again on 3-6!
    snap_ex1 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=5,
        stage_text="3-5",
        hp=85,
        gold=20,
        level=8,
        pop_current=1,
        pop_max=8,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "银狼lv999"},
        frontline_unit_costs={0: 4},
        frontline_item_counts={0: 3},
        occupied_equip_slots=[0],
        has_unequipped_item_slot0=True,
        raw_texts=[TextDetection("数据拷贝仪", 1.0, (1180, 130, 1320, 160))],
    )
    assert "备战识装" in runner.handle_snapshot(snap_ex1)
    msg_w1 = runner.handle_snapshot(snap_ex1)
    assert "备战拆装" in msg_w1 and "数据拷贝仪" in msg_w1
    assert runner._equip_slot_inspected is False
    assert runner._inspected_equip_name is None

    # Next round (3-6): surplus 数据拷贝仪 STILL in bag while 银狼lv999 is 3/3 full -> MUST NOT wrench again!
    snap_ex2 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=6,
        stage_text="3-6",
        hp=85,
        gold=20,
        level=8,
        pop_current=1,
        pop_max=8,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "银狼lv999"},
        frontline_unit_costs={0: 4},
        frontline_item_counts={0: 3},
        occupied_equip_slots=[0],
        has_unequipped_item_slot0=True,
        raw_texts=[TextDetection("数据拷贝仪", 1.0, (1180, 130, 1320, 160))],
    )
    assert "备战识装" in runner.handle_snapshot(snap_ex2)
    msg_w2 = runner.handle_snapshot(snap_ex2)
    assert "备战拆装" not in msg_w2


def test_rolldown_preserves_remaining_gold_across_ocr_drop_and_lobby_no_double_count() -> None:
    """Regression test for Round 4 3-7 rolldown & LOBBY counter:
    1. After refresh_shop (Gold=37), next frame with gold=None MUST keep 35G and keep rolling (not close shop!).
    2. Repeated LOBBY frames before screen transition MUST NOT double-increment runs_started.
    """
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    snap_r1 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=7,
        stage_text="3-7",
        hp=87,
        gold=37,
        level=8,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)],
    )
    msg1 = runner.handle_snapshot(snap_r1)
    assert "备战刷店(1)" in msg1
    assert runner._last_gold == 35

    # Next frame during shop card-flip animation: gold OCR briefly returns None -> MUST stay 35G and roll (2)!
    snap_r2 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=7,
        stage_text="3-7",
        hp=87,
        gold=None,
        level=8,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)],
    )
    msg2 = runner.handle_snapshot(snap_r2)
    assert "备战刷店(2)" in msg2
    assert "先收起商店" not in msg2
    assert runner._last_gold == 33

    # LOBBY repeated clicks must NOT double-count runs_started
    snap_lobby = GameSnapshot(
        state=ScreenState.LOBBY,
        action_buttons={"start_game": (1300, 780)},
    )
    assert "第 1 局" in runner.handle_snapshot(snap_lobby)
    assert "第 1 局" in runner.handle_snapshot(snap_lobby)
    assert runner.stats.runs_started == 1
    runner.stats.runs_completed = 1
    # Default auto_restart_loop=False stops cleanly after 1 completed run
    assert "自动停止" in runner.handle_snapshot(snap_lobby)
    # When auto_restart_loop=True, lobby proceeds cleanly to 第 2 局
    runner.settings.runtime.auto_restart_loop = True
    assert "第 2 局" in runner.handle_snapshot(snap_lobby)
    assert runner.stats.runs_started == 2


def test_round4_polish_bag_lock_ondemand_rec_consumable_sig_name_recovery_encounter_wait() -> None:
    """Covers all 5 Round-4 post-mortem fixes:
    1. Bag-synth locks slot[0]'s item name so lingering slot[1] tooltip never corrupts slot[0].
    2. Official recommendation query is on-demand: main-plan items equip directly without clicking support hero panels.
    3. Non-duplicator consumable (冶金炉) icon signature prevents re-clicking across Plane 3 rounds.
    4. Truncated detail-card OCR names ('刃' -> '千冶·刃', '光' -> '爻光') recover full hero name & backfill board slot.
    5. ENCOUNTER_CHOICE waits 1 frame when card text hasn't rendered yet instead of clicking an empty card.
    """
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 5. ENCOUNTER_CHOICE empty-text render wait -> clicks once readable
    snap_enc_empty = GameSnapshot(
        state=ScreenState.ENCOUNTER_CHOICE,
        choice_cards=[ChoiceCardInfo(0, "", "", (520, 480)), ChoiceCardInfo(1, "", "", (1080, 480))],
    )
    assert "等待遭遇卡片文字渲染" in runner.handle_snapshot(snap_enc_empty)
    snap_enc_ready = GameSnapshot(
        state=ScreenState.ENCOUNTER_CHOICE,
        choice_cards=[ChoiceCardInfo(0, "遭遇其一", "低难遭遇", (520, 480)), ChoiceCardInfo(1, "遭遇其二", "高难遭遇", (1080, 480))],
    )
    assert "稳血优先选择「遭遇其一」" in runner.handle_snapshot(snap_enc_ready)

    # 1 & 2. Bag-synth scans [0]=反重力皮靴, [1]=冷笑话引擎 -> locks slot[0]=反重力皮靴 even while [1]'s tooltip
    # stays on screen, AND equips directly to 银狼lv999 WITHOUT triggering 官方推荐采集 on unqueried support 花火!
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    frame[180:300, 1500:1570] = (140, 180, 200)
    # Put a distinct 冶金炉 icon at consumable[0] (x=0.920, y=0.150 -> px 1472, 135)
    frame[120:150, 1455:1490] = (60, 190, 230)
    runner._last_frame = frame

    def _prep_bag(tooltip: str) -> GameSnapshot:
        return GameSnapshot(
            state=ScreenState.PREP_PHASE,
            plane=3,
            node=2,
            stage_text="3-2",
            hp=95,
            gold=20,
            level=8,
            pop_current=2,
            pop_max=8,
            occupied_frontline_slots=[0, 1],
            frontline_unit_names={0: "银狼lv999", 1: "花火"},  # 花火 is NOT in unit_builds & NOT in rec cache!
            frontline_unit_costs={0: 4, 1: 2},
            frontline_item_counts={0: 1, 1: 0},
            occupied_equip_slots=[0, 1],
            has_unequipped_item_slot0=True,
            raw_texts=[TextDetection(tooltip, 1.0, (1180, 130, 1320, 160))] if tooltip else [],
        )

    assert "备战背包识装：检查槽位 [0]" in runner.handle_snapshot(_prep_bag(""))
    assert "备战背包识装：检查槽位 [1]" in runner.handle_snapshot(_prep_bag("反重力皮靴"))
    # Tooltip on screen is STILL slot[1]'s "冷笑话引擎", yet slot[0] must stay locked as "反重力皮靴" and go straight to 银狼lv999!
    msg_equip = runner.handle_snapshot(_prep_bag("冷笑话引擎"))
    assert "官方推荐采集" not in msg_equip
    assert "备战穿装" in msg_equip and "反重力皮靴" in msg_equip and "银狼lv999" in msg_equip

    # 3. Non-duplicator consumable (冶金炉) checked ONCE on 3-2, skipped on 3-4 when icon hasn't changed!
    snap_cons_32 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=2,
        stage_text="3-2",
        hp=95,
        gold=20,
        level=8,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "银狼lv999"},
        occupied_consumable_slots=[0],
    )
    assert "位面3检查消耗品槽位[0]" in runner.handle_snapshot(snap_cons_32)
    snap_cons_32_tip = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=2,
        stage_text="3-2",
        hp=95,
        gold=20,
        level=8,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "银狼lv999"},
        occupied_consumable_slots=[0],
        raw_texts=[TextDetection("冶金炉", 1.0, (1180, 130, 1320, 160))],
    )
    assert "暂保留" in runner.handle_snapshot(snap_cons_32_tip)

    # Next round (3-4) with identical 冶金炉 icon -> MUST NOT re-click consumable[0]!
    snap_cons_34 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=4,
        stage_text="3-4",
        hp=95,
        gold=20,
        level=8,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "银狼lv999"},
        occupied_consumable_slots=[0],
        action_buttons={"start_battle": (1515, 625)},
    )
    runner._shop_checked_this_node = True
    msg_34 = runner.handle_snapshot(snap_cons_34)
    assert "检查消耗品槽位" not in msg_34

    # 4. Truncated hero detail name ('刃' -> '千冶·刃') recovers full canonical name & backfills _confirmed_back_names!
    runner._rec_query_target = (False, 4, None)
    runner._rec_query_patch = None
    snap_rec_panel = GameSnapshot(
        state=ScreenState.DIALOG_CONFIRM,
        plane=3,
        node=4,
        stage_text="3-4",
        raw_texts=[
            TextDetection("推荐装备", 1.0, (700, 420, 820, 450)),
            TextDetection("刃", 1.0, (1240, 175, 1280, 200)),  # truncated from 千冶·刃!
        ],
    )
    msg_rec = runner.handle_snapshot(snap_rec_panel)
    assert "千冶·刃" in msg_rec
    assert runner._confirmed_back_names.get(4) == "千冶·刃"


def test_empty_frontline_never_forces_back_only_unit_when_front_or_both_on_bench_and_batch_orbs() -> None:
    """Regression test for Round 5 1-1:
    1. When frontline is empty, bench has 真珠(back) + 火花(both) -> MUST deploy 火花 to frontline FIRST (never 真珠!).
    2. Misplaced back-only unit in frontline moves directly to an empty backline slot when >=2 heroes sit in frontline.
    3. Multiple detected crystal orbs are collected in a single batched pass.
    """
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. Batch orb collection: 3 orbs collected in 1 tick!
    snap_orbs = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=1,
        stage_text="1-1",
        hp=100,
        gold=10,
        level=3,
        loot_orb_points=[(1200, 300), (1260, 320), (1320, 340)],
    )
    msg_orbs = runner.handle_snapshot(snap_orbs)
    assert "连点拾取右侧 3 颗晶矿" in msg_orbs
    assert sum(1 for ev in fake_client.events if ev[0] == "click") == 3

    # 2. Empty frontline with 真珠(back) & 火花(both) on bench -> MUST deploy 火花(both) to frontline, NOT 真珠(back)!
    fake_client.events.clear()
    snap_dep = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=1,
        stage_text="1-1",
        hp=100,
        gold=10,
        level=3,
        pop_current=0,
        pop_max=3,
        occupied_bench_slots=[0, 1],
        bench_unit_names={0: "真珠", 1: "火花"},
        bench_unit_roles={0: "back", 1: "both"},
        bench_unit_costs={0: 2, 1: 1},
    )
    msg_dep = runner.handle_snapshot(snap_dep)
    assert "火花" in msg_dep and "空前台[0]" in msg_dep
    assert "真珠" not in msg_dep

    # 3. Direct self-heal: misplaced 真珠(back) in frontline[0] moves straight to empty backline[0] when frontline has >=2 units
    snap_heal = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=2,
        stage_text="1-2",
        hp=100,
        gold=10,
        level=3,
        pop_current=2,
        pop_max=3,
        occupied_frontline_slots=[0, 1],
        frontline_unit_names={0: "真珠", 1: "火花"},
        frontline_unit_roles={0: "back", 1: "both"},
        occupied_backline_slots=[],
    )
    msg_heal = runner.handle_snapshot(snap_heal)
    assert "直接移回空后台[0]" in msg_heal and "真珠" in msg_heal


def test_single_pick_bond_action_selects_best_chimera_and_confirms_without_pingpong() -> None:
    """Regression test for Round 5 1-8 stall: 1-pick BOND_ACTION (e.g. 奇兽花园 奇美拉) must score, pick 1, and click 确认选择."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    vision = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    dets = [
        TextDetection("备战阶段", 1.0, (357, 27, 428, 51)),
        TextDetection("1-8", 1.0, (368, 49, 415, 80)),
        TextDetection("奇兽花园招聘", 1.0, (700, 100, 880, 130)),
        TextDetection("普通打工奇美拉", 1.0, (560, 210, 710, 240)),
        TextDetection("详情", 1.0, (615, 365, 655, 395)),
        TextDetection("银狼lv999专属奇美拉 金币速度", 1.0, (860, 210, 1080, 240)),
        TextDetection("详情", 1.0, (955, 365, 995, 395)),
        TextDetection("确认选择", 1.0, (740, 440, 860, 475)),
    ]
    snap = vision.analyze_from_detections(dummy, dets)
    assert snap.state == ScreenState.BOND_ACTION
    assert len(snap.choice_cards) == 2

    msg = runner.handle_snapshot(snap)
    assert "BOND_ACTION (单选)" in msg
    assert "银狼lv999专属奇美拉" in msg
    # Must click the winning card AND click 确认选择 immediately (no ping-pong between card 0 and card 1!)
    clicks = [ev[1] for ev in fake_client.events if ev[0] == "click"]
    assert len(clicks) == 2
    assert clicks[0][0] > 900  # clicked right card (x~975)
    assert clicks[1][2] == "确认羁绊单选"


def test_tea_break_subscreen_clicks_center_action_and_never_loops_on_empty_hub() -> None:
    """Regression test for Round 5 1-8 TEA_BREAK stall after clicking 享用茶歇:
    1. Prep screen with bottom-right '幕后茶歇' + '商店' must NOT be misclassified as TEA_BREAK.
    2. Tea Break sub-screen with a single center button ('摇一摇'/'离开茶歇') clicks that exact button immediately.
    3. Empty Tea Break animation/continue screen clicks center/confirm instead of looping on empty left slot (0.20, 0.775).
    """
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    vision = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    dummy = np.zeros((900, 1600, 3), dtype=np.uint8)
    # 1. 1-8 prep screen with 幕后茶歇 + 商店 (even if 购买经验 blinked off) stays PREP_PHASE!
    prep_dets = [
        TextDetection("备战阶段", 1.0, (357, 27, 428, 51)),
        TextDetection("1-8", 1.0, (368, 49, 415, 80)),
        TextDetection("幕后茶歇", 1.0, (1470, 608, 1555, 642)),
        TextDetection("商店", 1.0, (1332, 807, 1373, 830)),
    ]
    assert vision._classify_state(prep_dets, dummy) == ScreenState.PREP_PHASE

    # 2. Tea Break sub-screen with single centered '摇一摇' button -> clicks (800, 695) directly!
    sub_dets = [
        TextDetection("享用茶歇", 1.0, (700, 80, 900, 120)),
        TextDetection("摇一摇", 1.0, (750, 680, 850, 710)),
    ]
    snap_sub = vision.analyze_from_detections(dummy, sub_dets)
    assert snap_sub.state == ScreenState.TEA_BREAK
    msg_sub = runner.handle_snapshot(snap_sub)
    assert "摇一摇" in msg_sub
    assert fake_client.events[-1][1][:2] == (800, 695)

    # 3. Empty Tea Break sub-screen -> waits 2 frames, then clicks center (x=800), NEVER left-side (x=320)!
    fake_client.events.clear()
    empty_dets = [TextDetection("享用茶歇", 1.0, (700, 80, 900, 120))]
    snap_empty = vision.analyze_from_detections(dummy, empty_dets)
    assert "等待茶歇界面" in runner.handle_snapshot(snap_empty)
    assert "等待茶歇界面" in runner.handle_snapshot(snap_empty)
    msg_adv = runner.handle_snapshot(snap_empty)
    assert "点击画面中央推进" in msg_adv
    assert fake_client.events[-1][1][0] == 800


def test_in_bag_synthesis_clicks_green_checkmark_and_detects_open_confirm_bar() -> None:
    """Regression test for Round 5 1-9 stall:
    1. synthesize_equipment() drags slot_a -> slot_b AND immediately clicks the green ✓ confirmation pill below slot_b.
    2. VisionAnalyzer._detect_synthesis_confirm_button() detects an open green ✓ bar on PREP_PHASE and Priority #0 clicks it first!
    """
    import cv2

    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. synthesize_equipment drags slot 1 -> slot 2 AND clicks the green ✓ right below slot 2
    snap_base = GameSnapshot(state=ScreenState.PREP_PHASE, plane=1, node=9, stage_text="1-9")
    actions.synthesize_equipment(snap_base, 1, 2, "反重力皮靴")
    assert fake_client.events[0][0] == "drag"
    assert fake_client.events[1][0] == "click"
    assert "绿色对勾" in fake_client.events[1][1][2]

    # 2. Build a synthetic 1600x900 frame containing the orange bar + left red × pill + right green ✓ pill at (1520, 420)
    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    # Golden-orange confirmation bar (BGR ~ (70, 185, 245))
    frame[360:460, 1360:1585] = (70, 185, 245)
    # Companion left white oval pill + coral-red × around (1435, 420)
    cv2.ellipse(frame, (1435, 420), (36, 18), 0, 0, 360, (250, 250, 250), -1)
    cv2.line(frame, (1425, 410), (1445, 430), (110, 115, 245), 5)
    cv2.line(frame, (1445, 410), (1425, 430), (110, 115, 245), 5)
    # Bright white oval pill around (1520, 420) + vivid green checkmark ✓
    cv2.ellipse(frame, (1520, 420), (42, 20), 0, 0, 360, (250, 250, 250), -1)
    cv2.line(frame, (1508, 420), (1518, 430), (105, 195, 75), 5)
    cv2.line(frame, (1518, 430), (1534, 412), (105, 195, 75), 5)

    pt = VisionAnalyzer._detect_synthesis_confirm_button(frame)
    assert pt is not None
    assert abs(pt[0] - 1520) <= 8 and abs(pt[1] - 420) <= 8

    # Priority #0 in PREP_PHASE clicks the green ✓ BEFORE orbs/shop/start_battle!
    fake_client.events.clear()
    snap_open = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=9,
        stage_text="1-9",
        hp=64,
        gold=24,
        level=6,
        synthesis_confirm_point=pt,
        loot_orb_points=[(1340, 330)],
        action_buttons={"start_battle": (1515, 625)},
    )
    msg = runner.handle_snapshot(snap_open)
    assert "备战合装确认" in msg
    assert fake_client.events[-1][1][:2] == pt

    # 3. Standalone green-on-gold bag icon at (1549, 312) WITHOUT a companion left red × pill MUST return None!
    false_bag_icon = np.zeros((900, 1600, 3), dtype=np.uint8)
    false_bag_icon[280:345, 1515:1580] = (70, 185, 245)
    cv2.ellipse(false_bag_icon, (1549, 312), (24, 16), 0, 0, 360, (250, 250, 250), -1)
    cv2.line(false_bag_icon, (1540, 312), (1548, 320), (105, 195, 75), 5)
    cv2.line(false_bag_icon, (1548, 320), (1560, 304), (105, 195, 75), 5)
    assert VisionAnalyzer._detect_synthesis_confirm_button(false_bag_icon) is None


def test_official_role_positions_self_heals_back_unit_even_without_red_badge() -> None:
    """When live_game_config.role_positions marks 真珠 as 'back', runner moves 真珠 out of frontline even if visual red badge missed."""
    import cv2
    from cw_auto.strategy_square import LiveGameConfig

    bundle = ConfigBundle()
    bundle.live_game_config = LiveGameConfig(
        role_positions={"真珠": "back", "火花": "both", "银狼lv999": "front"}
    )
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    snap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=3,
        stage_text="1-3",
        hp=84,
        gold=12,
        level=4,
        pop_current=2,
        pop_max=4,
        occupied_frontline_slots=[0, 1],
        frontline_unit_names={0: "真珠", 1: "火花"},
        frontline_unit_roles={0: "both", 1: "both"},  # visual red-badge detector missed 真珠!
        occupied_backline_slots=[],
    )
    msg = runner.handle_snapshot(snap)
    assert "真珠" in msg and "直接移回空后台[0]" in msg


def test_animation_settling_gate_waits_for_static_frame_and_caps_waits() -> None:
    """Bug #1 regression: entering a new modal or detecting frame motion waits for animation to settle before clicking."""
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    frame_a = np.zeros((900, 1600, 3), dtype=np.uint8)
    frame_b = np.full((900, 1600, 3), 180, dtype=np.uint8)  # big transition flash/slide

    snap_modal = GameSnapshot(state=ScreenState.INVESTMENT_STRATEGY, plane=1, node=3, stage_text="1-3")
    # Frame 1: just entered INVESTMENT_STRATEGY -> waits 1 settle frame!
    msg1 = runner._check_animation_settling(frame_a, snap_modal)
    assert msg1 is not None and "等待动画结束" in msg1
    # Frame 2: screen still animating heavily (frame_a -> frame_b) -> waits 2nd settle frame!
    msg2 = runner._check_animation_settling(frame_b, snap_modal)
    assert msg2 is not None and "等待动画结束" in msg2
    # Frame 3: settled (same frame_b) -> proceeds immediately (None)!
    assert runner._check_animation_settling(frame_b, snap_modal) is None


def test_main_carry_beats_high_cost_non_carry_and_frees_full_frontline() -> None:
    """Bug #2 regression:
    1. Low-cost Main Carry (e.g. 2-cost 流萤) strictly outscores 5-cost non-carry teammate & replaces them when board is full.
    2. When frontline is 4/4 full while backline has an empty slot, a 'both' non-carry shifts to backline to free frontline for Main Carry.
    """
    from fixtures import make_firefly_team

    bundle = ConfigBundle()
    ff_team = make_firefly_team()  # carry_priority = ["流萤", "雪衣", "乱破", "风堇"]
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=ff_team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. 2-cost Main Carry 流萤 strictly beats 5-cost non-carry teammate (e.g. 灵砂/忘归人/off-team 5-cost)
    ff_val = runner.strategy.unit_board_value("流萤", cost_tier=2, zone="front")
    high_cost_support_val = runner.strategy.unit_board_value("忘归人", cost_tier=5, zone="front")
    high_cost_filler_val = runner.strategy.unit_board_value("无关五费", cost_tier=5, zone="front")
    assert ff_val - high_cost_support_val >= 400.0
    assert ff_val - high_cost_filler_val >= 900.0

    # 2. Full frontline (4/4) with empty backline (pop 4/5): non-carry 'both' unit shifts to backline for bench Main Carry 流萤!
    snap_shift = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=2,
        stage_text="2-2",
        hp=90,
        gold=30,
        level=5,
        pop_current=4,
        pop_max=5,
        occupied_frontline_slots=[0, 1, 2, 3],
        frontline_unit_names={0: "雪衣", 1: "波提欧", 2: "灵砂", 3: "忘归人"},
        frontline_unit_roles={0: "front", 1: "front", 2: "both", 3: "both"},
        frontline_unit_costs={0: 5, 1: 4, 2: 5, 3: 5},
        occupied_backline_slots=[],
        occupied_bench_slots=[0],
        bench_unit_names={0: "流萤"},
        bench_unit_roles={0: "front"},
        bench_unit_costs={0: 2},
    )
    msg_shift = runner.handle_snapshot(snap_shift)
    # 忘归人 (late.backline[3]) shifts straight to her exact 1-to-1 slot 空后台[3] to free frontline for 流萤!
    assert "忘归人" in msg_shift and "空后台[3]" in msg_shift

    # 3. Full board (pop 4/4, no empty slots): 2-cost Main Carry 流萤 directly replaces 5-cost non-carry on frontline!
    snap_full = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=3,
        stage_text="2-3",
        hp=90,
        gold=30,
        level=4,
        pop_current=4,
        pop_max=4,
        occupied_frontline_slots=[0, 1, 2, 3],
        frontline_unit_names={0: "雪衣", 1: "波提欧", 2: "灵砂", 3: "忘归人"},
        frontline_unit_roles={0: "front", 1: "front", 2: "front", 3: "front"},
        frontline_unit_costs={0: 5, 1: 4, 2: 5, 3: 5},
        occupied_backline_slots=[],
        occupied_bench_slots=[0],
        bench_unit_names={0: "流萤"},
        bench_unit_roles={0: "front"},
        bench_unit_costs={0: 2},
    )
    msg_swap = runner.handle_snapshot(snap_full)
    assert "流萤" in msg_swap and ("替换" in msg_swap or "备战换阵" in msg_swap)


def test_never_sell_aha_when_bench_full_and_feiying_yields_frontline() -> None:
    """Regression test for Round 5/6 Silver Wolf 3-2:
    1. Bench 9/9 with open board slot (8/9) & shop open -> closes shop to deploy instead of selling 星神★阿哈!
    2. Even at full board (9/9) & bench 9/9, 星神★阿哈 (#2 carry) is NEVER sold even against a 1-cost 真珠 pair!
    3. Backline-designated 绯英 sitting in frontline yields FIRST to frontline carry 星神★阿哈!
    """
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. Bench 9/9 while pop is 8/9 and shop is open -> MUST close shop to deploy, NEVER sell 星神★阿哈!
    bench_9 = {
        0: "银狼lv999",
        1: "银狼lv999",
        2: "星神★阿哈",
        3: "星神★阿哈",
        4: "真珠",
        5: "真珠",
        6: "花火",
        7: "花火",
        8: "千冶·刃",
    }
    snap_open = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=2,
        stage_text="3-2",
        hp=100,
        gold=20,
        level=9,
        pop_current=8,
        pop_max=9,
        shop_is_open=True,
        occupied_bench_slots=list(range(9)),
        bench_unit_names=bench_9,
        bench_unit_costs={0: 4, 1: 4, 2: 5, 3: 5, 4: 1, 5: 1, 6: 2, 7: 2, 8: 3},
        bench_unit_stars={i: 1 for i in range(9)},
    )
    msg_close = runner.handle_snapshot(snap_open)
    assert "先收起商店上阵而非卖核心" in msg_close
    assert "出售" not in msg_close

    # 2. Even when board is FULL (9/9) & bench 9/9 with single 1★ 星神★阿哈 vs 1-cost 真珠 pair -> MUST sell non-carry, NEVER 星神★阿哈!
    bench_full = {
        0: "银狼lv999",
        1: "星神★阿哈",
        2: "真珠",
        3: "真珠",
        4: "花火",
        5: "花火",
        6: "爻光",
        7: "爻光",
        8: "绯英",
    }
    snap_full_bench = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=2,
        stage_text="3-2",
        hp=100,
        gold=20,
        level=9,
        pop_current=9,
        pop_max=9,
        shop_is_open=True,
        occupied_bench_slots=list(range(9)),
        bench_unit_names=bench_full,
        bench_unit_costs={0: 4, 1: 5, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2},
        bench_unit_stars={i: 1 for i in range(9)},
    )
    msg_sell = runner.handle_snapshot(snap_full_bench)
    assert "星神★阿哈" not in msg_sell
    assert "银狼lv999" not in msg_sell
    assert "绯英" in msg_sell

    # 3. 绯英 (late.backline) in frontline yields to 星神★阿哈 (late.frontline #2 carry)
    assert runner.strategy.unit_board_value("绯英", 2, zone="front") < runner.strategy.unit_board_value("花火", 2, zone="front")
    snap_feiying = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=2,
        stage_text="3-2",
        hp=100,
        gold=20,
        level=8,
        pop_current=4,
        pop_max=4,
        occupied_frontline_slots=[0, 1, 2, 3],
        frontline_unit_names={0: "银狼lv999", 1: "花火", 2: "砂金·戏浪", 3: "绯英"},
        frontline_unit_roles={0: "front", 1: "front", 2: "front", 3: "both"},
        frontline_unit_costs={0: 4, 1: 2, 2: 4, 3: 2},
        occupied_bench_slots=[0],
        bench_unit_names={0: "星神★阿哈"},
        bench_unit_roles={0: "front"},
        bench_unit_costs={0: 5},
    )
    msg_rep = runner.handle_snapshot(snap_feiying)
    assert "星神★阿哈" in msg_rep and "绯英" in msg_rep and "替换" in msg_rep


def test_newly_bought_silverwolf_never_sold_as_unknown_and_strict_1to1_plan_slots() -> None:
    """Regression test for Silver Wolf bought->sold bug & strict 1-to-1 Main-Plan slot rule:
    1. Buying 银狼lv999 into slot[7] persists identity in _confirmed_bench_names[7] + _core_bench_slots
       so even if next frame's portrait match returns None at 9/9 bench, slot[7] is NEVER sold!
    2. Strict 1-to-1 plan slot placement: 花火 -> 前台[2], 绯英 -> 后台[3], and frontline plan heroes
       strictly beat backline plan heroes & 5-cost off-team units!
    """
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. Simulate shop buy of 银狼lv999 spawning into bench slot [7] making bench 9/9
    runner._prev_bench_slots = {0, 1, 2, 3, 4, 5, 6, 8}
    runner._just_bought_unit = True
    runner._pending_buy_unit_name = "银狼lv999"
    snap_after_buy = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=5,
        stage_text="3-5",
        hp=100,
        gold=14,
        level=9,
        pop_current=9,
        pop_max=9,
        shop_is_open=True,
        occupied_bench_slots=list(range(9)),
        # Portrait matcher temporarily returns None for slot [7] (buy sparkle) while slot [8] is 绯英
        bench_unit_names={0: "银狼lv999", 1: "星神★阿哈", 2: "真珠", 3: "真珠", 4: "花火", 5: "花火", 6: "爻光", 8: "绯英"},
        bench_unit_costs={0: 4, 1: 5, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 4, 8: 2},
        bench_unit_stars={i: 1 for i in range(9)},
    )
    msg_sell = runner.handle_snapshot(snap_after_buy)
    assert runner._confirmed_bench_names.get(7) == "银狼lv999"
    assert "银狼lv999" not in msg_sell
    assert "非目标打工牌[7]" not in msg_sell
    assert "绯英" in msg_sell

    # 2. Strict 1-to-1 slot placement: 花火 (late.frontline[2]) -> 空前台[2], 绯英 (late.backline[3]) -> 空后台[3]
    snap_deploy = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=1,
        stage_text="2-1",
        hp=100,
        gold=30,
        level=6,
        pop_current=2,
        pop_max=6,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "银狼lv999"},
        occupied_backline_slots=[0],
        backline_unit_names={0: "真珠"},
        occupied_bench_slots=[0, 1, 2],
        # 5-cost off-team filler vs 2-cost 花火 (late.frontline[2]) vs 2-cost 绯英 (late.backline[3])
        bench_unit_names={0: "无关五费", 1: "绯英", 2: "花火"},
        bench_unit_roles={0: "front", 1: "both", 2: "front"},
        bench_unit_costs={0: 5, 1: 2, 2: 2},
    )
    msg_d1 = runner.handle_snapshot(snap_deploy)
    # Frontline plan hero 花火 MUST deploy FIRST into exact 1-to-1 slot 空前台[2] (beating 5-cost filler AND backline 绯英)!
    assert "花火" in msg_d1 and "空前台[2]" in msg_d1

    # Next deploy: 绯英 (late.backline[3]) beats 5-cost off-team filler & lands in exact 1-to-1 slot 空后台[3]!
    snap_deploy2 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=1,
        stage_text="2-1",
        hp=100,
        gold=30,
        level=6,
        pop_current=3,
        pop_max=6,
        occupied_frontline_slots=[0, 2],
        frontline_unit_names={0: "银狼lv999", 2: "花火"},
        occupied_backline_slots=[0],
        backline_unit_names={0: "真珠"},
        occupied_bench_slots=[0, 1],
        bench_unit_names={0: "无关五费", 1: "绯英"},
        bench_unit_roles={0: "front", 1: "both"},
        bench_unit_costs={0: 5, 1: 2},
    )
    msg_d2 = runner.handle_snapshot(snap_deploy2)
    assert "绯英" in msg_d2 and "空后台[3]" in msg_d2

    # 3. Early-phase frontline bridge vs strict backline & late.frontline liberation:
    #    - In Plane 1 early (1-3, Lv.4) with only 1 frontline hero (波提欧), 火花 (early.frontline, late.backline, both)
    #      MUST deploy to FRONTLINE so we never run a 1-hero frontline!
    import cv2
    from cw_auto.strategy_square import LiveGameConfig

    bundle.live_game_config = LiveGameConfig(
        role_positions={
            "银狼lv999": "front",
            "星神★阿哈": "front",
            "花火": "front",
            "砂金·戏浪": "front",
            "真珠": "back",
            "爻光": "back",
            "火花": "both",
            "绯英": "both",
            "波提欧": "front",
            "长夜月": "both",
        }
    )
    snap_early_hh = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=3,
        stage_text="1-3",
        hp=84,
        gold=15,
        level=4,
        pop_current=3,
        pop_max=4,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "波提欧"},
        frontline_unit_roles={0: "front"},
        occupied_backline_slots=[0, 1],
        backline_unit_names={0: "真珠", 1: "爻光"},
        occupied_bench_slots=[0],
        bench_unit_names={0: "火花"},
        bench_unit_roles={0: "both"},
        bench_unit_costs={0: 2},
    )
    msg_hh = runner.handle_snapshot(snap_early_hh)
    assert "火花" in msg_hh and "空前台" in msg_hh

    # 3b. Active Frontline Reinforce (2a-1): if frontline only has 1 hero (波提欧) while 火花/绯英 ('both') sit in backline,
    #     promote 火花 straight from backline -> empty frontline!
    snap_promote = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=4,
        stage_text="1-4",
        hp=86,
        gold=20,
        level=4,
        pop_current=4,
        pop_max=4,
        occupied_frontline_slots=[0],
        frontline_unit_names={0: "波提欧"},
        frontline_unit_roles={0: "front"},
        occupied_backline_slots=[0, 1, 2],
        backline_unit_names={0: "真珠", 1: "爻光", 2: "火花"},
        occupied_bench_slots=[],
    )
    msg_promote = runner.handle_snapshot(snap_promote)
    assert "备战前排补位" in msg_promote and "火花" in msg_promote and "空前台" in msg_promote

    # 3c. Regression for 1-9: 绯英 ('both', early.frontline) standing in front[1] MUST NOT be kicked out by 2a
    #     in favor of off-team 长夜月!
    snap_no_kick = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=9,
        stage_text="1-9",
        hp=90,
        gold=50,
        level=6,
        pop_current=6,
        pop_max=6,
        occupied_frontline_slots=[0, 1],
        frontline_unit_names={0: "波提欧", 1: "绯英"},
        frontline_unit_roles={0: "front", 1: "both"},
        occupied_backline_slots=[0, 1, 2],
        backline_unit_names={0: "真珠", 1: "爻光", 2: "火花"},
        occupied_bench_slots=[0],
        bench_unit_names={0: "长夜月"},
        bench_unit_roles={0: "both"},
        bench_unit_costs={0: 3},
        action_buttons={"start_battle": (1515, 625)},
    )
    msg_nk = runner.handle_snapshot(snap_no_kick)
    assert "长夜月" not in msg_nk and "错位" not in msg_nk

    # 3d. Late-frontline liberation (2b): when frontline is 4/4 full (holding 绯英) and 星神★阿哈 (late.frontline)
    #     arrives on bench while backline has room, 绯英 smoothly retreats to her exact 1-to-1 late.backline[3]!
    snap_liberate = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=5,
        stage_text="2-5",
        hp=90,
        gold=40,
        level=7,
        pop_current=6,
        pop_max=7,
        occupied_frontline_slots=[0, 1, 2, 3],
        frontline_unit_names={0: "银狼lv999", 1: "花火", 2: "砂金·戏浪", 3: "绯英"},
        frontline_unit_roles={0: "front", 1: "front", 2: "front", 3: "both"},
        occupied_backline_slots=[0, 1],
        backline_unit_names={0: "真珠", 1: "爻光"},
        occupied_bench_slots=[0],
        bench_unit_names={0: "星神★阿哈"},
        bench_unit_roles={0: "front"},
        bench_unit_costs={0: 5},
    )
    msg_lib = runner.handle_snapshot(snap_liberate)
    assert "星神★阿哈" in msg_lib and "绯英" in msg_lib and "空后台[3]" in msg_lib

    # 4. #1 Late Main Carry 银狼lv999 sitting at front[2] while front[0] holds another unit -> aligns straight to front[0]!
    snap_align = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=1,
        node=2,
        stage_text="1-2",
        hp=100,
        gold=10,
        level=3,
        pop_current=3,
        pop_max=3,
        occupied_frontline_slots=[0, 1, 2],
        frontline_unit_names={0: "花火", 1: "砂金·戏浪", 2: "银狼lv999"},
        frontline_unit_roles={0: "front", 1: "front", 2: "front"},
        occupied_backline_slots=[],
    )
    msg_align = runner.handle_snapshot(snap_align)
    assert "备战主C归位" in msg_align and "银狼lv999" in msg_align and "[0]号位" in msg_align


def test_red_bag_item_priority_data_copier_cross_zone_and_bench_cleanup() -> None:
    """
    Regression suite for Round 7 (2-7 stuck_prep.png) fixes:
      1. Color-agnostic equip bag detection catches red-background icons (高周波电锯 G<115) so slots [0,1,2] never vanish.
      2. Multi-slot bag scan prioritizes Silver Wolf exclusive 数据拷贝仪 (slot[2]) ahead of basic items & wrenches full 3/3 银狼lv999.
      3. Plane 2+ cleans up recognized 2-3 cost off-team bench clutter (海瑟音/云璃) & stops blind empty rolls when bench_tight.
      4. Cross-zone board upgrade replaces 1★ off-team frontline fillers (波提欧/流萤) with bench team heroes (千冶·刃 / 爻光).
    """
    import cv2
    from cw_auto.strategy_square import LiveGameConfig

    bundle = ConfigBundle()
    bundle.live_game_config = LiveGameConfig(
        role_positions={
            "银狼lv999": "front",
            "星神★阿哈": "front",
            "花火": "front",
            "砂金·戏浪": "front",
            "真珠": "back",
            "爻光": "back",
            "火花": "both",
            "绯英": "both",
            "千冶·刃": "both",
            "波提欧": "front",
            "流萤": "front",
            "海瑟音": "both",
            "云璃": "front",
        }
    )
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1. Color-agnostic equip detection on synthetic frame: slot[0]=bright red icon (G<115), slot[1]=gold, slot[2]=purple, [3..5]=dark empty
    va = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    frame = np.full((900, 1600, 3), (55, 40, 140), dtype=np.uint8)
    for idx, base_bgr in ((0, (80, 70, 245)), (1, (180, 210, 235)), (2, (220, 165, 225))):
        ex, ey = bundle.layout.equipment_slots[idx]
        cx, cy = int(ex * 1600), int(ey * 900)
        frame[cy - 22 : cy + 22, cx - 26 : cx + 26] = base_bgr
        # High-contrast white icon strokes inside the tile
        for off in (-14, -4, 6, 14):
            cv2.line(frame, (cx - 18, cy + off), (cx + 18, cy - off), (250, 250, 250), 2)
    assert va._detect_occupied_equip_slots(frame) == [0, 1, 2]

    # 2. Bag scan finds [0]=折叠小刀, [1]=永动机, [2]=数据拷贝仪 -> picks slot[2] 数据拷贝仪 FIRST & wrenches full 3/3 银狼lv999!
    runner._last_frame = frame
    snap_bag_0 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=7,
        stage_text="2-7",
        hp=85,
        gold=44,
        level=7,
        pop_current=4,
        pop_max=4,
        occupied_frontline_slots=[0, 1],
        frontline_unit_names={0: "银狼lv999", 1: "火花"},
        frontline_unit_costs={0: 3, 1: 2},
        frontline_item_counts={0: 3, 1: 1},
        occupied_backline_slots=[0, 1],
        backline_unit_names={0: "真珠", 1: "爻光"},
        occupied_equip_slots=[0, 1, 2],
        has_unequipped_item_slot0=True,
    )
    assert "检查槽位 [0]" in runner.handle_snapshot(snap_bag_0)
    snap_bag_0.raw_texts = [TextDetection("折叠小刀", 1.0, (1180, 130, 1320, 160))]
    assert "检查槽位 [1]" in runner.handle_snapshot(snap_bag_0)
    snap_bag_0.raw_texts = [TextDetection("永动机", 1.0, (1180, 130, 1320, 160))]
    assert "检查槽位 [2]" in runner.handle_snapshot(snap_bag_0)
    snap_bag_0.raw_texts = [TextDetection("数据拷贝仪", 1.0, (1180, 130, 1320, 160))]
    msg_sw_wrench = runner.handle_snapshot(snap_bag_0)
    assert "数据拷贝仪" in msg_sw_wrench and "银狼lv999" in msg_sw_wrench and "扳手" in msg_sw_wrench

    # 3a. Plane 2+ recognized 2-3 cost off-team clutter (海瑟音/云璃) is proactively sold at 8/9 even while shop is open!
    snap_sell = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=7,
        stage_text="2-7",
        hp=88,
        gold=50,
        level=7,
        shop_is_open=True,
        pop_current=7,
        pop_max=7,
        occupied_bench_slots=[0, 1, 2, 3, 4, 5, 6, 7],
        bench_unit_names={0: "绯英", 1: "火花", 2: "千冶·刃", 3: "海瑟音", 4: "火花", 5: "银狼lv999", 6: "云璃", 7: "真珠"},
        bench_unit_costs={0: 2, 1: 2, 2: 4, 3: 2, 4: 2, 5: 3, 6: 3, 7: 1},
        bench_unit_stars={i: 1 for i in range(8)},
    )
    msg_sell = runner.handle_snapshot(snap_sell)
    assert "出售" in msg_sell and ("海瑟音" in msg_sell or "云璃" in msg_sell)

    # 3b. When bench_tight=True (8/9 packed with ONLY target units), strategy caps paid rolls (never burns 14 rolls)!
    snap_tight = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=7,
        stage_text="2-7",
        hp=88,
        gold=68,
        level=7,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关牌", matched_unit=None, cost=2) for i in range(5)],
    )
    dec_tight = runner.strategy.plan_prep_turn(snap_tight, refreshes_used_this_node=2, bench_tight=True)
    assert not dec_tight.should_refresh and dec_tight.ready_for_battle

    # 4a. Cross-zone Case A: full board (7/7), frontline has 1★ off-team 波提欧/流萤 -> 千冶·刃 ('both') swaps directly!
    runner._last_frame = None
    snap_cross_a = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=7,
        stage_text="2-7",
        hp=85,
        gold=40,
        level=7,
        pop_current=7,
        pop_max=7,
        occupied_frontline_slots=[0, 1, 2, 3],
        frontline_unit_names={0: "银狼lv999", 1: "波提欧", 2: "流萤", 3: "火花"},
        frontline_unit_roles={0: "front", 1: "front", 2: "front", 3: "both"},
        frontline_unit_costs={0: 3, 1: 1, 2: 2, 3: 2},
        occupied_backline_slots=[0, 1, 3],
        backline_unit_names={0: "真珠", 1: "爻光", 3: "绯英"},
        occupied_bench_slots=[0],
        bench_unit_names={0: "千冶·刃"},
        bench_unit_roles={0: "both"},
        bench_unit_costs={0: 4},
    )
    msg_ca = runner.handle_snapshot(snap_cross_a)
    assert "跨区换阵" in msg_ca and "千冶·刃" in msg_ca and ("波提欧" in msg_ca or "流萤" in msg_ca)

    # 4b. Cross-zone Case B: strictly backline team hero 爻光 on bench, frontline has 4 units incl. off-team 波提欧,
    #     backline has open slot & bench has open slot -> drags 波提欧 down to bench to free pop for 爻光!
    snap_cross_b = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=6,
        stage_text="2-6",
        hp=85,
        gold=40,
        level=6,
        pop_current=6,
        pop_max=6,
        occupied_frontline_slots=[0, 1, 2, 3],
        frontline_unit_names={0: "银狼lv999", 1: "波提欧", 2: "流萤", 3: "火花"},
        frontline_unit_roles={0: "front", 1: "front", 2: "front", 3: "both"},
        frontline_unit_costs={0: 3, 1: 1, 2: 2, 3: 2},
        occupied_backline_slots=[0, 3],
        backline_unit_names={0: "真珠", 3: "绯英"},
        occupied_bench_slots=[0],
        bench_unit_names={0: "爻光"},
        bench_unit_roles={0: "back"},
        bench_unit_costs={0: 2},
    )
    msg_cb = runner.handle_snapshot(snap_cross_b)
    assert "跨区换阵" in msg_cb and "下回备战席" in msg_cb and "爻光" in msg_cb


def test_max_level_cap_peppy_lock_8_of_9_rolling_and_halo_esc_reset() -> None:
    """
    Regression suite for the 4 stuck points from Round 8:
      1. '满级 Lv.7' (控制规模) + runtime unchanged-gold fallback stops buy_exp infinite loop at 3-1 and rolls instead.
      2. Un-wrenchable special mascot slot (佩佩 with 3 locked emblems) is locked for the run after 1 unchanged wrench.
      3. Bench at 8/9 (1 open slot) still rolls surplus gold (only 9/9 restricts), and orb cap allows >12 pickups.
      4. Transitioning PREP_PHASE -> PROTAGONIST_HALO resets _start_battle_attempts_this_node so return never hits ESC.
    """
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    # 1a. Vision detects '满级' in level_and_pop ROI -> is_max_level=True -> strategy skips leveling & rolls!
    va = VisionAnalyzer(None, bundle.layout, team, bundle.recipes)  # type: ignore[arg-type]
    snap_vis = GameSnapshot(state=ScreenState.PREP_PHASE, plane=3, node=1, stage_text="3-1", hp=100, gold=145)
    va._parse_level_and_pop(
        snap_vis,
        [
            TextDetection("满级", 0.99, (215, 720, 265, 745)),
            TextDetection("Lv.7", 0.99, (215, 755, 275, 790)),
        ],
    )
    assert snap_vis.level == 7 and snap_vis.is_max_level is True
    dec_max = runner.strategy.plan_prep_turn(snap_vis, refreshes_used_this_node=0)
    assert not dec_max.should_level_up and dec_max.should_refresh

    # 1b. Runtime safety fallback: even if OCR misses '满级', 2 buy_exp clicks with unchanged gold/level auto-cap!
    snap_cap = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=1,
        stage_text="3-1",
        hp=100,
        gold=145,
        level=7,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", matched_unit=None, cost=2) for i in range(5)],
    )
    assert "备战升级" in runner.handle_snapshot(snap_cap)  # click 1
    assert "备战升级" in runner.handle_snapshot(snap_cap)  # click 2 (streak=1)
    msg_after_cap = runner.handle_snapshot(snap_cap)      # streak=2 -> auto-capped -> switches to refresh!
    assert runner._level_capped_this_run is True
    assert "备战升级" not in msg_after_cap and "备战刷店" in msg_after_cap

    # 2. Immovable mascot slot (佩佩 at 后台[5] with 3 locked emblems): wrench fails to reduce 3 -> locks (False, 5)!
    runner._reset_run_state()
    snap_peppy = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=6,
        stage_text="2-6",
        hp=100,
        gold=80,
        level=7,
        pop_current=7,
        pop_max=7,
        occupied_frontline_slots=[0, 1, 2, 3],
        frontline_unit_names={0: "银狼lv999", 1: "火花", 2: "绯英", 3: "花火"},
        occupied_backline_slots=[0, 1, 5],
        backline_unit_names={0: "真珠", 1: "爻光"},  # slot 5 unrecognized 1-cost mascot Peppy with 3 emblems!
        backline_unit_costs={0: 1, 1: 2, 5: 1},
        backline_item_counts={0: 1, 1: 1, 5: 3},
        occupied_bench_slots=[0],
        bench_unit_names={0: "千冶·刃"},
        bench_unit_roles={0: "back"},
        bench_unit_costs={0: 4},
        action_buttons={"start_battle": (1515, 625)},
    )
    msg_p1 = runner.handle_snapshot(snap_peppy)
    assert "免费扳手" in msg_p1 and "后台[5]" in msg_p1
    # Next frame: Peppy STILL has 3 emblems -> (False, 5) locked for the run, never wrenched or swapped again!
    msg_p2 = runner.handle_snapshot(snap_peppy)
    assert (False, 5) in runner._locked_board_slots
    assert "后台[5]" not in msg_p2

    # 3. Bench at 8/9 (1 open slot) still rolls surplus gold at max Lv.7!
    snap_8of9 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=6,
        stage_text="2-6",
        hp=100,
        gold=113,
        level=7,
        is_max_level=True,
        shop_is_open=True,
        pop_current=7,
        pop_max=7,
        occupied_bench_slots=[0, 1, 2, 3, 4, 5, 6, 7],
        bench_unit_names={0: "绯英", 1: "花火", 2: "火花", 3: "真珠", 4: "真珠", 5: "花火", 6: "银狼lv999", 7: "爻光"},
        bench_unit_costs={i: 2 for i in range(8)},
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", matched_unit=None, cost=2) for i in range(5)],
    )
    msg_roll_8 = runner.handle_snapshot(snap_8of9)
    assert "备战刷店" in msg_roll_8

    # 4. Entering PROTAGONIST_HALO resets _start_battle_attempts_this_node so returning to PREP never fires ESC!
    runner._start_battle_attempts_this_node = 2
    snap_halo = GameSnapshot(
        state=ScreenState.PROTAGONIST_HALO,
        plane=2,
        node=7,
        stage_text="2-7",
        hp=100,
        gold=120,
        choice_cards=[
            ChoiceCardInfo(0, "全阶共鸣", "输出强化", center_px=(500, 450)),
            ChoiceCardInfo(1, "前台专家", "前台增伤", center_px=(1100, 450)),
        ],
    )
    runner.handle_snapshot(snap_halo)
    assert runner._start_battle_attempts_this_node == 0


def test_ai_fallback_guardrail_self_healing_rules_and_circuit_breakers(tmp_path) -> None:
    """
    Verify:
      1. AIFallbackAdvisor parses JSON cleanly and blocks dangerous surrender clicks ('放弃并结算').
      2. Verified AI recovery auto-saves a local rule to ai_learned_rules.json so repeat encounters hit locally in 0ms.
      3. Refresh-locked circuit breaker stops paid refreshes after 2 identical shop draws.
      4. Unsellable bench slot circuit breaker skips an unchanged bench slot and sells another.
    """
    from cw_auto.ai_fallback import AIFallbackAdvisor
    from cw_auto.models import AIFallbackConfig

    cfg = AIFallbackConfig(enabled=True, api_key="sk-test", model="deepseek-flash", auto_learn_rules=True)
    advisor = AIFallbackAdvisor(cfg, tmp_path)

    # 1. Dangerous click guardrail blocks clicking '放弃并结算' outside SETTLEMENT
    snap_danger = GameSnapshot(
        state=ScreenState.UNKNOWN,
        raw_texts=[TextDetection("放弃并结算", 0.99, (740, 500, 860, 540))],
    )
    bad_dec = advisor._parse_decision_json(
        '{"action":"click","x":0.500,"y":0.578,"reason":"点击放弃","rule_keywords":["放弃","结算"]}'
    )
    assert bad_dec is not None
    assert advisor._validate_decision(bad_dec, snap_danger) is None

    # 2. Mocked DeepSeek Flash recovery -> verify screen changed -> rule auto-saved -> next hit is local (0 API calls)!
    frame_before = np.zeros((900, 1600, 3), dtype=np.uint8)
    frame_after = np.full((900, 1600, 3), 180, dtype=np.uint8)
    snap_popup = GameSnapshot(
        state=ScreenState.UNKNOWN,
        stage_text="2-3",
        raw_texts=[
            TextDetection("泡泡狼骇入改造", 0.99, (650, 120, 950, 165)),
            TextDetection("双黄金策略方案", 0.99, (1000, 420, 1240, 465)),
        ],
    )
    captured_payloads = []

    def _fake_post(_payload, timeout=None):
        captured_payloads.append(_payload)
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"action":"click","x":0.700,"y":0.490,"reason":"选择双黄金策略",'
                            '"rule_keywords":["泡泡狼骇入改造","双黄金策略方案"]}'
                        )
                    }
                }
            ]
        }

    advisor._post_chat = _fake_post  # type: ignore[method-assign]
    dec1 = advisor.advise(frame_before, snap_popup, ["[UNKNOWN] 等待"], "银狼", "UNKNOWN停留超8s")
    assert dec1 is not None and dec1.action == "click" and dec1.source == "ai"
    assert captured_payloads and captured_payloads[0]["max_tokens"] >= 2048
    assert captured_payloads[0].get("reasoning_effort") == "low"
    assert (tmp_path / "data" / "ai_incidents").exists()

    # 2b. Shop Card Preview modal ('角色详情' + '购买') classifies as DIALOG_CONFIRM and presses ESC!
    va_prev = VisionAnalyzer(None, ConfigBundle().layout, make_silverwolf_team(), ConfigBundle().recipes)  # type: ignore[arg-type]
    shop_preview_texts = [
        TextDetection("绯英", 0.99, (700, 170, 740, 195)),
        TextDetection("角色详情", 0.99, (580, 790, 660, 825)),
        TextDetection("购买", 0.99, (990, 790, 1050, 825)),
    ]
    assert va_prev._classify_state(shop_preview_texts, frame_before) == ScreenState.DIALOG_CONFIRM

    snap_after = GameSnapshot(state=ScreenState.PREP_PHASE, stage_text="2-3")
    learn_msg = advisor.verify_pending_outcome(frame_after, snap_after)
    assert learn_msg is not None and "已自动热写入统一规则库" in learn_msg
    rules_file = tmp_path / "config" / "screen_rules.json"
    assert rules_file.exists()

    # Re-load fresh advisor from disk -> matches locally with 0 API calls & includes safety excludes!
    advisor2 = AIFallbackAdvisor(cfg, tmp_path)
    matched = advisor2.match_learned_rule(snap_popup)
    assert matched is not None and matched.source == "learned_rule" and matched.x == 0.7
    # Safety check: AI-learned rule MUST NOT fire on normal PREP_PHASE (auto-excluded '备战阶段'/'购买经验'!)
    snap_prep_guard = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        raw_texts=[
            TextDetection("泡泡狼骇入改造", 0.99, (650, 120, 950, 165)),
            TextDetection("双黄金策略方案", 0.99, (1000, 420, 1240, 465)),
            TextDetection("备战阶段", 0.99, (200, 50, 280, 80)),
        ],
    )
    assert advisor2.match_learned_rule(snap_prep_guard) is None

    # 2c. True Hot-Reload + Auto-Circuit-Breaker on unified `screen_rules.json`:
    import json as _json
    import os as _os
    from cw_auto.rule_engine import ScreenRuleEngine

    eng = ScreenRuleEngine(rules_file)
    # Manually write a new user/hot-reload rule to disk -> engine picks it up on next match() with zero restart!
    doc = _json.loads(rules_file.read_text(encoding="utf-8"))
    doc["rules"].append(
        {
            "id": "hot_custom_modal",
            "source": "user",
            "priority": 95,
            "enabled": True,
            "match_all": ["神秘茶歇盲盒"],
            "match_any": [],
            "exclude_any": [],
            "action": "press_key",
            "key": "ESC",
            "reason": "热更新测试关闭盲盒",
        }
    )
    rules_file.write_text(_json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    st_now = rules_file.stat()
    _os.utime(rules_file, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 5_000_000))
    hot_hit = eng.match(GameSnapshot(state=ScreenState.UNKNOWN, raw_texts=[TextDetection("神秘茶歇盲盒", 0.99, (700, 200, 900, 240))]))
    assert hot_hit is not None and hot_hit.id == "hot_custom_modal"

    # Auto-circuit-breaker: AI rule fails to change screen 3 consecutive times -> auto-disabled!
    ai_rule = eng.match(snap_popup, allow_builtin=False, allow_ai=True)
    assert ai_rule is not None and ai_rule.enabled is True
    for attempt in range(3):
        eng.mark_rule_executed(ai_rule, frame_before, snap_popup)
        eng.verify_last_rule_outcome(frame_before, snap_popup)  # frame 1 unchanged
        cb_msg = eng.verify_last_rule_outcome(frame_before, snap_popup)  # frame 2 unchanged -> fail += 1
        if attempt == 2:
            assert cb_msg is not None and "已自动禁用" in cb_msg
    assert eng.match(snap_popup, allow_builtin=False, allow_ai=True) is None

    # 3. Refresh-locked circuit breaker: 2 refreshes with identical shop cards -> stops rolling!
    bundle = ConfigBundle()
    team = make_silverwolf_team()
    fake_client = FakeClient()
    actions = GameActionController(fake_client, bundle.layout)  # type: ignore[arg-type]
    runner = CurrencyWarsRunner(bundle=bundle, team=team, client=fake_client, actions=actions)  # type: ignore[arg-type]

    snap_ref = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=6,
        stage_text="2-6",
        hp=100,
        gold=80,
        level=8,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text=f"锁定卡{i}", matched_unit=None, cost=2) for i in range(5)],
    )
    assert "备战刷店(1)" in runner.handle_snapshot(snap_ref)
    assert "备战刷店(2)" in runner.handle_snapshot(snap_ref)
    msg_locked = runner.handle_snapshot(snap_ref)
    assert runner._refresh_locked_this_node is True
    assert "备战刷店" not in msg_locked

    # 4. Unsellable bench slot circuit breaker: selling slot 0 leaves identical portrait -> skips slot 0!
    runner._last_frame = np.full((900, 1600, 3), 120, dtype=np.uint8)
    snap_unsell = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=7,
        stage_text="2-7",
        hp=100,
        gold=50,
        level=7,
        pop_current=7,
        pop_max=7,
        occupied_bench_slots=[0, 1, 2, 3, 4, 5, 6, 7, 8],
        bench_unit_names={0: "波提欧", 1: "海瑟音", 2: "绯英", 3: "火花", 4: "花火", 5: "真珠", 6: "爻光", 7: "银狼lv999", 8: "星神★阿哈"},
        bench_unit_costs={0: 1, 1: 2, 2: 2, 3: 2, 4: 2, 5: 1, 6: 2, 7: 3, 8: 5},
        bench_unit_stars={i: 1 for i in range(9)},
    )
    msg_s1 = runner.handle_snapshot(snap_unsell)
    assert "波提欧" in msg_s1
    # Next frame: slot 0 STILL holds 波提欧 with identical portrait -> skips slot 0 and sells 海瑟音!
    msg_s2 = runner.handle_snapshot(snap_unsell)
    assert 0 in runner._unsellable_bench_slots
    assert "海瑟音" in msg_s2

    # 5. Periodic cycle stall detector catches 4-step tooltip loop (A->B->C->D x3) when progress is unchanged,
    #    while ignoring legitimate rapid buy_exp clicks where gold/exp changes!
    runner._recent_action_keys.clear()
    same_prog = ("PREP_PHASE", "3-4", 50, 8, 12, 8, 6, 3)
    for _ in range(3):
        for act in ("PREP_PHASE:检查槽位[0]", "PREP_PHASE:检查槽位[1]", "PREP_PHASE:检查槽位[2]", "PREP_PHASE:合成高周波电锯"):
            runner._recent_action_keys.append((act, same_prog))
    cyc = runner._detect_periodic_action_cycle()
    assert cyc is not None and "4 步周期死循环" in cyc

    runner._recent_action_keys.clear()
    for step_i in range(4):
        prog = ("PREP_PHASE", "2-1", 66 - step_i * 4, 6, 4 + step_i * 4, 5, 6, 0)
        runner._recent_action_keys.append(("PREP_PHASE:备战升级", prog))
    assert runner._detect_periodic_action_cycle() is None

    # 6. Failed bag-synthesis pair (0, 1, 高周波电锯) is NEVER retried infinitely in the same node!
    runner._reset_run_state()
    runner._last_frame = np.full((900, 1600, 3), 100, dtype=np.uint8)
    snap_synth = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=4,
        stage_text="3-4",
        hp=90,
        gold=30,
        level=8,
        pop_current=2,
        pop_max=2,
        occupied_frontline_slots=[0, 1],
        frontline_unit_names={0: "银狼lv999", 1: "花火"},
        frontline_item_counts={0: 0, 1: 0},
        occupied_equip_slots=[0, 1],
        has_unequipped_item_slot0=True,
    )
    assert "检查槽位 [0]" in runner.handle_snapshot(snap_synth)
    snap_synth.raw_texts = [TextDetection("折叠小刀", 1.0, (1180, 130, 1320, 160))]
    assert "检查槽位 [1]" in runner.handle_snapshot(snap_synth)
    snap_synth.raw_texts = [TextDetection("幸运星", 1.0, (1180, 130, 1320, 160))]
    assert "合成核心装备「高周波电锯」" in runner.handle_snapshot(snap_synth)
    # Suppose synthesis drag failed & slots [0, 1] still show 折叠小刀 + 幸运星 -> next scan skips failed pair & equips!
    snap_synth.raw_texts = []
    assert "检查槽位 [0]" in runner.handle_snapshot(snap_synth)
    snap_synth.raw_texts = [TextDetection("折叠小刀", 1.0, (1180, 130, 1320, 160))]
    assert "检查槽位 [1]" in runner.handle_snapshot(snap_synth)
    snap_synth.raw_texts = [TextDetection("幸运星", 1.0, (1180, 130, 1320, 160))]
    msg_after_fail = runner.handle_snapshot(snap_synth)
    assert "合成核心装备「高周波电锯」" not in msg_after_fail
    assert "备战穿装" in msg_after_fail

    # 7. Equipment tooltip open ('进阶装备'/'合成公式') suppresses false synthesis_confirm_point clicks!
    snap_tooltip_synth = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=4,
        stage_text="3-4",
        hp=90,
        gold=26,
        level=8,
        synthesis_confirm_point=(1538, 374),
        raw_texts=[
            TextDetection("武器大师", 1.0, (1180, 130, 1320, 160)),
            TextDetection("进阶装备", 1.0, (1180, 165, 1320, 195)),
            TextDetection("合成公式", 1.0, (1180, 560, 1320, 590)),
        ],
        action_buttons={"start_battle": (1515, 625)},
    )
    msg_tt = runner.handle_snapshot(snap_tooltip_synth)
    assert "备战合装确认" not in msg_tt

































