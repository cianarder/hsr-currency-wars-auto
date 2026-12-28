from __future__ import annotations

from cw_auto.config_loader import ConfigBundle


def test_load_all_configs_without_local_presets() -> None:
    bundle = ConfigBundle()
    assert bundle.settings.window.expected_width == 1600
    assert bundle.settings.window.expected_height == 900
    assert bundle.settings.runtime.default_team == "live:1"
    assert len(bundle.layout.shop_slots) == 5
    assert len(bundle.layout.choice_slots) == 3
    assert len(bundle.recipes.basic_items) == 8
    # No static local preset teams should be loaded
    assert bundle.teams == {}
    assert not (bundle.config_dir / "teams").exists()


def test_equipment_recipe_lookup() -> None:
    bundle = ConfigBundle()
    assert bundle.recipes.find_result("光能电池", "光能电池") == "永动机"
    assert bundle.recipes.find_result("折叠小刀", "幸运星") == "高周波电锯"
    assert bundle.recipes.find_result("幸运星", "折叠小刀") == "高周波电锯"
    assert bundle.recipes.find_result("以太钻头", "以太钻头") == "虫洞掘进钻头"
    assert bundle.recipes.find_result("折叠小刀", "轮滑鞋") == "火力风暴潮"


def test_strategy_square_live_lineup_conversion() -> None:
    from cw_auto.strategy_square import LiveGameConfig, lineup_to_team_config, merge_live_recipes

    bundle = ConfigBundle()
    live_cfg = LiveGameConfig(
        season_id="2",
        version="4.7",
        role_bonds={"银狼lv999": ["欢愉", "幻月游戏"], "星神★阿哈": ["欢愉"]},
        basic_items=["幸运星", "折叠小刀"],
        recipes={"测试新神装": ("幸运星", "折叠小刀")},
    )
    assert merge_live_recipes(bundle.recipes, live_cfg) == 1
    assert bundle.recipes.find_result("幸运星", "折叠小刀") in ("高周波电锯", "测试新神装")

    sample_lineup = {
        "id": "6ae2e8a44dedc0ec578a8fae",
        "title": "【6欢愉5幻月游戏】养猪厂厂长银狼",
        "nickname": "NO37底片",
        "tourn_detail": {
            "labels": [{"id": "3", "text": "速升8级"}],
            "order_basic": [{"name": "幸运星"}, {"name": "折叠小刀"}],
            "first_fight_augments": [{"name": "阿哈大悦"}, {"name": "幻月集结"}],
            "role_stages": [
                {
                    "stage": "Final",
                    "front_roles": [
                        {
                            "name": "银狼LV.999",
                            "rarity": "4",
                            "star": 3,
                            "is_carry": True,
                            "first_equipments": [{"name": "高周波电锯"}, {"name": "火力风暴潮"}],
                            "first_spot_lights": [{"name": "枯海行者"}, {"name": "疾行派对客"}],
                        },
                        {
                            "name": "星神★阿哈",
                            "rarity": "5",
                            "star": 2,
                            "is_carry": False,
                            "first_equipments": [{"name": "永动机"}],
                            "first_spot_lights": [{"name": "飞速进场"}],
                        },
                    ],
                    "back_roles": [{"name": "真珠", "rarity": "1", "star": 2, "is_carry": False}],
                }
            ],
        },
    }
    team = lineup_to_team_config(sample_lineup, game_config=live_cfg)
    assert team.pace == "fast_8"
    assert team.carry_priority[0] == "银狼lv999"
    assert "银狼lv999" in team.economy.three_star_targets
    assert team.equipment.unit_builds["银狼lv999"] == ["高周波电锯", "火力风暴潮"]
    assert "枯海行者" in team.protagonist_halos["银狼lv999"]
    assert "阿哈大悦" in team.preferred_strategies
    assert "欢愉" in team.preferred_bonds


def test_parse_lineup_spec_supports_url_id_rank_share_code_and_keyword() -> None:
    from cw_auto.strategy_square import parse_lineup_spec

    assert parse_lineup_spec(
        "https://act.miyoushe.com/sr/event/currency-wars/index.html#/lineup/6ae2e8a44dedc0ec578a8fb5"
    ) == ("id", "6ae2e8a44dedc0ec578a8fb5")
    assert parse_lineup_spec("6ae2e8a44dedc0ec578a8fb5") == ("id", "6ae2e8a44dedc0ec578a8fb5")
    assert parse_lineup_spec("live:6ae2e8a44dedc0ec578a8fb5") == ("id", "6ae2e8a44dedc0ec578a8fb5")
    assert parse_lineup_spec("#12") == ("rank", "12")
    assert parse_lineup_spec("live:3") == ("rank", "3")
    assert parse_lineup_spec("15") == ("rank", "15")
    assert parse_lineup_spec("##Hjs0ZvZbA58D6kHHzYpzTx0ApVkEDqCfvPOEyYCv6K4=##") == (
        "share_code",
        "Hjs0ZvZbA58D6kHHzYpzTx0ApVkEDqCfvPOEyYCv6K4=",
    )
    assert parse_lineup_spec("Hjs0ZvZbA58D6kHHzYpzTx0ApVkEDqCfvPOEyYCv6K4=") == (
        "share_code",
        "Hjs0ZvZbA58D6kHHzYpzTx0ApVkEDqCfvPOEyYCv6K4=",
    )
    assert parse_lineup_spec("遐蝶") == ("keyword", "遐蝶")


def test_gui_state_persistence_and_default_auto_restart_false(tmp_path) -> None:
    bundle = ConfigBundle()
    assert bundle.settings.runtime.auto_restart_loop is False

    # Use isolated config_dir for round-trip persistence check
    bundle.config_dir = tmp_path
    assert bundle.load_gui_state() == {}
    saved = {
        "mode": "collection",
        "dry_run": True,
        "auto_restart_loop": False,
        "save_debug_frames": True,
        "auto_minimize": False,
        "selected_lineup_id": "6ae2e8a44dedc0ec578a8fb5",
        "selected_is_custom": True,
    }
    bundle.save_gui_state(saved)
    assert bundle.load_gui_state() == saved


def test_multi_carry_strictly_orders_by_is_carry_then_frontline_then_leftmost() -> None:
    """When a Strategy Square plan flags >=2 is_carry heroes, priority MUST be:
    is_carry=True FIRST -> frontline BEFORE backline -> leftmost slot FIRST (ignoring rarity/cost!).
    """
    from cw_auto.strategy_square import lineup_to_team_config

    multi_carry_lineup = {
        "id": "multicarry1234567890abcd",
        "title": "双主C测试方案",
        "tourn_detail": {
            "role_stages": [
                {
                    "stage": "Final",
                    "front_roles": [
                        {"name": "辅助A", "rarity": "5", "star": 2, "is_carry": False, "first_equipments": [{"name": "永动机"}]},
                        {"name": "低费左主C", "rarity": "1", "star": 2, "is_carry": True},
                        {"name": "高费右主C", "rarity": "5", "star": 3, "is_carry": True, "first_equipments": [{"name": "高周波电锯"}]},
                    ],
                    "back_roles": [
                        {"name": "后台五费主C", "rarity": "5", "star": 3, "is_carry": True, "first_equipments": [{"name": "火力风暴潮"}]},
                        {"name": "后台辅助B", "rarity": "4", "star": 2, "is_carry": False},
                    ],
                }
            ]
        },
    }
    team = lineup_to_team_config(multi_carry_lineup)
    # 1st: 低费左主C (front slot 1, is_carry=True) beats 5-cost 右主C (front slot 2) AND 5-cost 后台主C!
    assert team.carry_priority == ["低费左主C", "高费右主C", "后台五费主C", "辅助A"]
    assert team.id == "live_multicarry1234567890abcd"


def test_blue_3cost_carry_slow_rolls_at_lv7_in_plane2_and_buys_main_carry_first() -> None:
    """Blue 3-cost Main Carry (e.g. 银狼lv999, rarity=3) MUST slow-roll at peak-odds Lv.7 in Plane 2
    before pushing Lv.8 in Plane 3, and ALWAYS buy #1 Main Carry ahead of other shop cards.
    """
    from cw_auto.models import GameSnapshot, ScreenState, ShopSlotInfo
    from cw_auto.strategy import StrategyEngine
    from cw_auto.strategy_square import LiveGameConfig, lineup_to_team_config

    bundle = ConfigBundle()
    live_cfg = LiveGameConfig(
        role_rarities={"银狼lv999": 3, "星神★阿哈": 5, "花火": 2},
    )
    sw_blue_lineup = {
        "id": "6ae2e8a44dedc0ec578a8fae",
        "title": "养猪厂厂长银狼",
        "tourn_detail": {
            "labels": [{"text": "速升8级"}],
            "role_stages": [
                {
                    "stage": "Final",
                    "front_roles": [
                        {"name": "银狼LV.999", "rarity": "3", "star": 3, "is_carry": True},
                        {"name": "星神★阿哈", "rarity": "5", "star": 2, "is_carry": False},
                    ],
                    "back_roles": [{"name": "花火", "rarity": "2", "star": 2, "is_carry": False}],
                }
            ],
        },
    }
    team = lineup_to_team_config(sw_blue_lineup, game_config=live_cfg)
    assert team.economy.primary_carry_cost == 3
    assert team.pace == "roll_7"
    assert team.economy.roll_start_level == 7

    engine = StrategyEngine(bundle.settings, team, bundle.recipes)
    # Plane 2 (2-4) at Lv.7, HP=100, Gold=56 -> MUST slow-roll at Lv.7 (peak blue odds!), NOT rush Lv.8!
    snap_p2 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=4,
        stage_text="2-4",
        hp=100,
        gold=56,
        level=7,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)],
    )
    d_p2 = engine.plan_prep_turn(snap_p2)
    assert d_p2.should_refresh is True and d_p2.should_level_up is False

    # Plane 3 (3-1) at Lv.7, HP=100, Gold=56 -> NOW pushes EXP to Lv.8!
    snap_p3 = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=3,
        node=1,
        stage_text="3-1",
        hp=100,
        gold=56,
        level=7,
        shop_is_open=True,
        shop_slots=[ShopSlotInfo(index=i, raw_text="无关", cost=2) for i in range(5)],
    )
    d_p3 = engine.plan_prep_turn(snap_p3)
    assert d_p3.should_level_up is True

    # Shop has both 星神★阿哈 (slot 0) and #1 Main Carry 银狼lv999 (slot 3) with only 4G -> MUST buy 银狼lv999 FIRST!
    snap_buy = GameSnapshot(
        state=ScreenState.PREP_PHASE,
        plane=2,
        node=2,
        stage_text="2-2",
        hp=90,
        gold=4,
        level=7,
        shop_is_open=True,
        shop_slots=[
            ShopSlotInfo(index=0, raw_text="星神★阿哈", matched_unit="星神★阿哈", cost=5, is_highlighted=True),
            ShopSlotInfo(index=3, raw_text="银狼lv999", matched_unit="银狼lv999", cost=3, is_highlighted=True),
        ],
    )
    d_buy = engine.plan_prep_turn(snap_buy)
    assert d_buy.buy_shop_indices == [3]





