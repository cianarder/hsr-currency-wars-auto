from __future__ import annotations

from cw_auto.models import (
    EconomyConfig,
    PhaseRoster,
    TeamConfig,
    TeamEquipmentConfig,
)


def make_silverwolf_team() -> TeamConfig:
    """In-memory fast_8 Silver Wolf Elation TeamConfig fixture for offline unit tests."""
    return TeamConfig(
        id="live_silverwolf_fixture",
        name="【6欢愉5幻月游戏】养猪厂厂长银狼",
        pace="fast_8",
        economy=EconomyConfig(
            min_interest_gold=50,
            roll_start_level=7,
            target_level=8,
            max_level=9,
            panic_roll_hp=55,
            three_star_targets=["银狼lv999", "花火"],
        ),
        phases={
            "early": PhaseRoster(
                target_pop=5,
                frontline=["火花", "绯英", "花火", "银狼lv999"],
                backline=["真珠"],
            ),
            "mid": PhaseRoster(
                target_pop=7,
                frontline=["火花", "花火", "星神★阿哈", "银狼lv999"],
                backline=["真珠", "绯英", "爻光"],
            ),
            "late": PhaseRoster(
                target_pop=9,
                frontline=["银狼lv999", "星神★阿哈", "花火", "砂金·戏浪"],
                backline=["真珠", "爻光", "火花", "绯英", "千冶·刃"],
            ),
        },
        unit_aliases={
            "银狼lv999": ["银狼", "银狼lv", "银狼999"],
            "星神★阿哈": ["阿哈", "星神阿哈", "星神"],
            "砂金·戏浪": ["砂金戏浪", "戏浪", "砂金"],
            "千冶·刃": ["千冶刃", "千治刃", "千冶", "千治"],
            "爻光": ["爻光", "艾光", "千星商会光"],
        },
        carry_priority=["银狼lv999", "星神★阿哈", "砂金·戏浪", "花火"],
        preferred_bonds=["欢愉", "幻月游戏", "幻乐之主", "千星商会", "星核猎手"],
        protagonist_halos={
            "银狼lv999": ["三项冠军", "枯海行者", "乱披风拳法", "疾行派对客", "自我拷贝", "遇强则强", "普攻精英", "先声夺人"],
            "星神★阿哈": ["信心激励", "飞速进场", "疾行派对客", "如履添翼", "速度专家", "自我拷贝", "遇强则强"],
            "_fallback": ["遇强则强", "枯海行者", "速度专家", "前台专家", "如履添翼", "自我拷贝"],
        },
        equipment=TeamEquipmentConfig(
            basic_priority=["幸运星", "折叠小刀", "轮滑鞋", "光能电池", "和平手枪", "以太钻头"],
            advanced_priority=["高周波电锯", "火力风暴潮", "永动机", "未唱名面具", "武器大师", "胜利之旗"],
            unit_builds={
                "银狼lv999": ["高周波电锯", "火力风暴潮", "未唱名面具", "反重力皮靴", "热血沸腾拳", "杀红眼", "幸运星", "折叠小刀", "轮滑鞋"],
                "星神★阿哈": ["永动机", "武器大师", "胜利之旗", "冷笑话引擎", "反重力皮靴", "光能电池", "和平手枪"],
                "砂金·戏浪": ["很硬的甲", "自适应外骨骼", "痛觉阻断芯片", "绝对热量", "胜利之旗", "光能盾牌", "量产型装甲", "生命之花"],
            },
        ),
        preferred_strategies=["阿哈大悦", "幻月集结", "三三三", "本金充裕", "利息", "采购专员", "小复制", "免费刷新", "扩充团队", "经验"],
        preferred_environments=["轮岗", "长线利好", "人才下沉", "经济过热", "增发货币", "欢愉", "幻月游戏"],
    )


def make_firefly_team() -> TeamConfig:
    """In-memory roll_6 Firefly Break TeamConfig fixture for offline unit tests."""
    return TeamConfig(
        id="live_firefly_fixture",
        name="【6击破3星核猎手】击破星核猎手",
        pace="roll_6",
        economy=EconomyConfig(
            min_interest_gold=50,
            roll_start_level=6,
            target_level=8,
            max_level=9,
            panic_roll_hp=55,
            three_star_targets=["流萤", "乱破"],
        ),
        phases={
            "early": PhaseRoster(target_pop=4, frontline=["流萤", "波提欧", "忘归人", "灵砂"], backline=[]),
            "mid": PhaseRoster(target_pop=6, frontline=["流萤", "波提欧", "忘归人", "灵砂"], backline=["大丽花", "乱破"]),
            "late": PhaseRoster(target_pop=9, frontline=["雪衣", "流萤", "波提欧", "风堇"], backline=["乱破", "开拓者", "大丽花", "忘归人", "千冶·刃"]),
        },
        unit_aliases={"流萤": ["流萤", "流茧"], "千冶·刃": ["千冶刃", "千冶"], "忘归人": ["忘归人", "停云"]},
        carry_priority=["流萤", "雪衣", "乱破", "风堇"],
        preferred_bonds=["击破", "星核猎手", "星间旅人", "少女乐队"],
        protagonist_halos={
            "流萤": ["伤痕击破者", "双数成阵", "前台专家"],
            "雪衣": ["虚弱猎手", "星间旅人", "五冕之王"],
            "_fallback": ["伤痕击破者", "前台专家", "双数成阵"],
        },
        equipment=TeamEquipmentConfig(
            basic_priority=["以太钻头", "折叠小刀", "和平手枪", "轮滑鞋", "光能电池", "幸运星"],
            advanced_priority=["虫洞掘进钻头", "斩首行动", "碎星斩舰刀", "星航履", "蓄能帆", "行星钻地弹"],
            unit_builds={
                "流萤": ["虫洞掘进钻头", "碎星斩舰刀", "斩首行动", "火力风暴潮", "以太钻头", "折叠小刀", "轮滑鞋"],
                "雪衣": ["虫洞掘进钻头", "星航履", "蓄能帆", "以太钻头", "光能电池"],
                "乱破": ["虫洞掘进钻头", "高周波电锯", "火力风暴潮", "以太钻头", "幸运星"],
            },
        ),
        preferred_strategies=["战术义眼", "采购专员", "市场活力", "击破", "星核猎手", "利息", "本金充裕"],
        preferred_environments=["轮岗", "长线利好", "人才下沉", "击破", "星核猎手", "火药味"],
    )


def make_castorice_team() -> TeamConfig:
    """In-memory roll_7 Castorice Summon TeamConfig fixture for offline unit tests."""
    return TeamConfig(
        id="live_castorice_fixture",
        name="【6召唤3黄金大饭店】遐蝶嗷呜嗷呜",
        pace="roll_7",
        economy=EconomyConfig(
            min_interest_gold=50,
            roll_start_level=7,
            target_level=7,
            max_level=9,
            panic_roll_hp=55,
            three_star_targets=["遐蝶", "知更鸟·晴歌"],
        ),
        phases={
            "early": PhaseRoster(target_pop=5, frontline=["长夜月", "万敌", "海瑟音", "景元"], backline=["灵砂"]),
            "mid": PhaseRoster(target_pop=7, frontline=["遐蝶", "长夜月", "知更鸟·晴歌", "万敌"], backline=["景元", "赛飞儿", "符玄"]),
            "late": PhaseRoster(target_pop=9, frontline=["遐蝶", "昔涟", "风堇", "万敌"], backline=["知更鸟·晴歌", "景元", "藿藿", "长夜月", "符玄"]),
        },
        unit_aliases={"知更鸟·晴歌": ["知更鸟晴歌", "晴歌", "知更鸟"], "遐蝶": ["遐蝶", "瑕蝶"]},
        carry_priority=["遐蝶", "昔涟", "风堇", "万敌"],
        preferred_bonds=["召唤", "黄金大饭店", "奇兽花园", "治疗", "能量", "反击"],
        protagonist_halos={
            "遐蝶": ["三项冠军", "枯海行者", "风眼骑士"],
            "昔涟": ["虚弱猎手", "信心激励", "黑洞引力"],
            "_fallback": ["三项冠军", "枯海行者", "信心激励"],
        },
        equipment=TeamEquipmentConfig(
            basic_priority=["量产型装甲", "和平手枪", "生命之花", "幸运星", "折叠小刀", "光能电池"],
            advanced_priority=["永动机", "未唱名面具", "热血沸腾拳", "高周波电锯", "武器大师", "信心注入器"],
            unit_builds={
                "遐蝶": ["未唱名面具", "热血沸腾拳", "高周波电锯", "杀红眼", "生命之环", "幸运星", "折叠小刀"],
                "昔涟": ["永动机", "武器大师", "信心注入器", "光能电池", "和平手枪"],
                "风堇": ["绝对热量", "痛觉阻断芯片", "胜利之旗", "生命之环", "很硬的甲", "生命之花", "量产型装甲"],
            },
        ),
        preferred_strategies=["幸运之子", "采购专员", "打人就打脸", "三三三", "本金充裕", "召唤", "黄金大饭店", "利息"],
        preferred_environments=["轮岗", "长线利好", "人才下沉", "增发货币", "经济过热", "召唤", "黄金大饭店"],
    )
