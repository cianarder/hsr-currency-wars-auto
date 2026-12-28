from __future__ import annotations

import json
import logging
import re
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from cw_auto.models import (
    EconomyConfig,
    EquipmentRecipeBook,
    PhaseRoster,
    TeamConfig,
    TeamEquipmentConfig,
)

logger = logging.getLogger(__name__)

API_BASE = "https://act-api-takumi.miyoushe.com/event/rpgcurrencywar"
STRATEGY_SQUARE_URL = (
    "https://act.miyoushe.com/sr/event/currency-wars/index.html#/lineup/home?tab=recommend"
)


def _default_headers() -> Dict[str, str]:
    return {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://act.miyoushe.com/",
        "Origin": "https://act.miyoushe.com",
        "Content-Type": "application/json",
        "x-rpc-platform": "pc",
        "x-rpc-lang": "zh-cn",
        "x-rpc-device_id": str(uuid.uuid4()),
        "x-rpc-currencywar-tourn": "tourn",
    }


def _http_get_json(path: str, timeout: float = 10.0) -> Dict[str, Any]:
    req = urllib.request.Request(f"{API_BASE}{path}", headers=_default_headers(), method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(path: str, payload: Dict[str, Any], timeout: float = 10.0) -> Dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{API_BASE}{path}", data=body, headers=_default_headers(), method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def canonicalize_unit_name(name: str) -> str:
    """Normalize Miyoushe hero names to match local OCR / PortraitBank conventions."""
    s = (name or "").strip().replace("•", "·")
    if s.lower() == "银狼lv.999" or s.lower() == "银狼lv999":
        return "银狼lv999"
    return s


def _build_unit_aliases(unit_names: List[str]) -> Dict[str, List[str]]:
    aliases: Dict[str, List[str]] = {}
    for name in unit_names:
        cands: List[str] = []
        if "·" in name:
            parts = name.split("·")
            cands.extend([name.replace("·", ""), name.replace("·", "•"), parts[0], parts[-1]])
        if "★" in name:
            parts = name.split("★")
            cands.extend([name.replace("★", ""), parts[-1]])
        if "lv999" in name.lower():
            cands.extend(["银狼LV.999", "银狼", "银狼lv", "银狼999"])
        if name == "爻光":
            cands.extend(["艾光", "千星商会光"])
        if name == "千冶·刃":
            cands.extend(["千治刃", "千治"])
        if name == "遐蝶":
            cands.append("瑕蝶")
        if name == "流萤":
            cands.append("流茧")
        dedup = []
        for c in cands:
            c = c.strip()
            if c and c != name and c not in dedup:
                dedup.append(c)
        if dedup:
            aliases[name] = dedup
    return aliases


def _infer_pace_and_economy(
    labels: List[str],
    three_star_targets: List[str],
    primary_carry_cost: int = 0,
) -> Tuple[str, EconomyConfig]:
    """
    Determine optimal leveling/rolling pace anchored on #1 Main Carry's peak-odds level:
      - 1-cost (白卡主C): peak odds at Lv.5 -> roll_5
      - 2-cost (绿卡主C, e.g. 流萤): peak odds at Lv.6 -> roll_6
      - 3-cost (蓝卡主C, e.g. 银狼lv999 / 遐蝶): peak odds at Lv.7 -> roll_7 (slow-roll Lv.7 in Plane 2, push Lv.8 in Plane 3!)
      - 4/5-cost (紫/金卡主C, e.g. 阿格莱雅): peak odds at Lv.8~9 -> fast_8
    """
    joined = " ".join(labels)
    if primary_carry_cost == 1:
        pace = "roll_5"
        roll_start, target_lvl, max_lvl = 5, 8, 9
    elif primary_carry_cost == 2:
        pace = "roll_6"
        roll_start, target_lvl, max_lvl = 6, 8, 9
    elif primary_carry_cost == 3:
        pace = "roll_7"
        roll_start, target_lvl, max_lvl = 7, 8, 9
    elif "速升9" in joined or "速9" in joined:
        pace = "fast_8"
        roll_start, target_lvl, max_lvl = 7, 9, 9
    elif "速升8" in joined or "速8" in joined or "8级" in joined:
        pace = "fast_8"
        roll_start, target_lvl, max_lvl = 7, 8, 9
    elif "6级" in joined or "5级" in joined:
        pace = "roll_6"
        roll_start, target_lvl, max_lvl = (5 if "5级" in joined else 6), 8, 9
    elif "7级" in joined:
        pace = "roll_7"
        roll_start, target_lvl, max_lvl = 7, 8, 9
    else:
        pace = "fast_8"
        roll_start, target_lvl, max_lvl = 7, 8, 9

    return pace, EconomyConfig(
        min_interest_gold=50,
        roll_start_level=roll_start,
        target_level=target_lvl,
        max_level=max_lvl,
        panic_roll_hp=55,
        primary_carry_cost=primary_carry_cost,
        three_star_targets=three_star_targets,
    )


def format_count_zh(count: int) -> str:
    if count >= 10000:
        return f"{count / 10000:.1f}万"
    return str(count)


@dataclass
class LiveGameConfig:
    season_id: str = ""
    version: str = ""
    role_bonds: Dict[str, List[str]] = field(default_factory=dict)
    role_positions: Dict[str, str] = field(default_factory=dict)  # hero_name -> "front" | "back" | "both"
    role_rarities: Dict[str, int] = field(default_factory=dict)  # hero_name -> 1..5 rarity cost tier
    basic_items: List[str] = field(default_factory=list)
    recipes: Dict[str, Tuple[str, str]] = field(default_factory=dict)


@dataclass
class LiveLineupSummary:
    id: str
    title: str
    author: str
    favour_count: int
    like_count: int
    pace_labels: List[str] = field(default_factory=list)
    version: str = ""
    share_code: str = ""
    raw_item: Dict[str, Any] = field(default_factory=dict)

    @property
    def team_id(self) -> str:
        # Use full 24-char ID (first 8 chars are a shared timestamp prefix across official lineups!)
        return f"live_{self.id}"

    def display_label(self, rank: int) -> str:
        pace_tag = f" [{'/'.join(self.pace_labels)}]" if self.pace_labels else ""
        return (
            f"🔥 #{rank} {self.title}{pace_tag} "
            f"(收藏{format_count_zh(self.favour_count)} / 喜欢{format_count_zh(self.like_count)})"
        )


def fetch_live_game_config(timeout: float = 10.0) -> LiveGameConfig:
    """Fetch live Currency Wars S2 hero bonds & equipment synthesis recipes from Miyoushe Strategy Square."""
    resp = _http_get_json("/game/config?game=hkrpg", timeout=timeout)
    if resp.get("retcode") != 0:
        raise RuntimeError(f"Strategy Square config API error: {resp.get('retcode')} {resp.get('message')}")
    data = resp.get("data") or {}

    role_bonds: Dict[str, List[str]] = {}
    role_positions: Dict[str, str] = {}
    role_rarities: Dict[str, int] = {}
    pos_map = {"Front": "front", "Back": "back", "Common": "both"}
    for role in data.get("role_list") or []:
        if not role:
            continue
        rname = canonicalize_unit_name(role.get("name", ""))
        bonds = [
            t.get("name", "").strip()
            for t in (role.get("trait_details") or [])
            if t and t.get("name")
        ]
        if rname and bonds:
            role_bonds[rname] = bonds
        fbt = str(role.get("front_back_type") or "").strip()
        if rname and fbt in pos_map:
            role_positions[rname] = pos_map[fbt]
        try:
            rar = int(role.get("rarity") or 0)
            if rname and 1 <= rar <= 5 and rname not in role_rarities:
                role_rarities[rname] = rar
        except (TypeError, ValueError):
            pass

    basic_items: List[str] = []
    recipes: Dict[str, Tuple[str, str]] = {}
    for eq in data.get("equipment_list") or []:
        if not eq:
            continue
        ename = (eq.get("name") or "").strip()
        if not ename:
            continue
        comp_list = eq.get("compose_list") or []
        if not comp_list:
            # Basic equipment components have no compose_list and priority == "1"
            if str(eq.get("priority", "")) == "1" and ename not in basic_items:
                basic_items.append(ename)
            continue
        for comp in comp_list:
            children = [
                (c.get("name") or "").strip()
                for c in (comp.get("childrens") or [])
                if c and c.get("name")
            ]
            if len(children) == 2:
                recipes[ename] = (children[0], children[1])
                break

    return LiveGameConfig(
        season_id=str(data.get("season_id") or ""),
        version=str(data.get("rpg_game_lineup_tourn_filter") or data.get("rpg_game_big_version") or ""),
        role_bonds=role_bonds,
        role_positions=role_positions,
        role_rarities=role_rarities,
        basic_items=basic_items,
        recipes=recipes,
    )


def fetch_top_live_lineups(
    top_n: int = 10,
    max_pages: int = 3,
    timeout: float = 10.0,
) -> List[LiveLineupSummary]:
    """
    Query the official Miyoushe Strategy Square live, paginate across recommended lineups,
    rank by favorites + likes descending, and return the Top N lineups.
    """
    seen: Dict[str, LiveLineupSummary] = {}
    next_token = ""
    for page in range(1, max_pages + 1):
        payload = {
            "game": "hkrpg",
            "page": str(page),
            "limit": "20",
            "lineup_type": "Tourn",
            "next_page_token": next_token,
        }
        resp = _http_post_json("/game/lineup/index", payload, timeout=timeout)
        if resp.get("retcode") != 0:
            raise RuntimeError(f"Strategy Square index API error: {resp.get('retcode')} {resp.get('message')}")
        data = resp.get("data") or {}
        items = data.get("list") or []
        if not items:
            break
        for it in items:
            lid = str(it.get("id") or "").strip()
            if not lid:
                continue
            inter = (it.get("game_data") or {}).get("interact") or {}
            fav = int(inter.get("favour") or 0)
            like = int(inter.get("like") or 0)
            td = it.get("tourn_detail") or {}
            labels = [
                (lb.get("text") or lb.get("name") or "").strip()
                for lb in (td.get("labels") or [])
                if lb and (lb.get("text") or lb.get("name"))
            ]
            summary = LiveLineupSummary(
                id=lid,
                title=(it.get("title") or "").strip() or f"热门方案 {lid[:6]}",
                author=(it.get("nickname") or "").strip(),
                favour_count=fav,
                like_count=like,
                pace_labels=labels,
                version=str(td.get("rpg_game_big_version") or ""),
                share_code=str(td.get("share_code") or ""),
                raw_item=it,
            )
            prev = seen.get(lid)
            if prev is None or (summary.favour_count, summary.like_count) > (prev.favour_count, prev.like_count):
                seen[lid] = summary
        next_token = str(data.get("next_page_token") or "")
        if not next_token:
            break

    ranked = sorted(
        seen.values(),
        key=lambda s: (s.favour_count, s.like_count),
        reverse=True,
    )
    return ranked[:top_n]


def lineup_to_team_config(
    lineup: Dict[str, Any],
    game_config: Optional[LiveGameConfig] = None,
) -> TeamConfig:
    """Convert a live Miyoushe Strategy Square lineup JSON object into a full validated TeamConfig."""
    lid = str(lineup.get("id") or "custom").strip()
    title = (lineup.get("title") or "").strip() or f"攻略广场方案 {lid[:6]}"
    td = lineup.get("tourn_detail") or {}

    stage_map = {"Early": "early", "Middle": "mid", "Final": "late"}
    phases: Dict[str, PhaseRoster] = {}
    three_star_targets: List[str] = []
    carry_candidates: List[Tuple[int, int, int, str]] = []
    role_rarities_local: Dict[str, int] = {}
    unit_builds: Dict[str, List[str]] = {}
    protagonist_halos: Dict[str, List[str]] = {}
    all_units_seen: List[str] = []

    for st in td.get("role_stages") or []:
        st_key = stage_map.get(str(st.get("stage") or ""))
        if not st_key:
            continue
        front_names: List[str] = []
        back_names: List[str] = []
        for is_front, roles in (
            (True, st.get("front_roles") or []),
            (False, st.get("back_roles") or []),
        ):
            zone_slot_idx = 0
            for r in roles:
                if not r or not r.get("name"):
                    continue
                uname = canonicalize_unit_name(r["name"])
                if is_front:
                    front_names.append(uname)
                else:
                    back_names.append(uname)
                if uname not in all_units_seen:
                    all_units_seen.append(uname)

                if st_key == "late":
                    star = int(r.get("star") or 1)
                    try:
                        rar_val = int(r.get("rarity") or 0)
                        if 1 <= rar_val <= 5:
                            role_rarities_local[uname] = rar_val
                    except (TypeError, ValueError):
                        pass
                    is_carry = bool(r.get("is_carry"))
                    eq1 = [(e.get("name") or "").strip() for e in (r.get("first_equipments") or []) if e and e.get("name")]
                    eq2 = [(e.get("name") or "").strip() for e in (r.get("second_equipments") or []) if e and e.get("name")]
                    h1 = [(h.get("name") or "").strip() for h in (r.get("first_spot_lights") or []) if h and h.get("name")]
                    h2 = [(h.get("name") or "").strip() for h in (r.get("second_spot_lights") or []) if h and h.get("name")]

                    if star >= 3 and uname not in three_star_targets:
                        three_star_targets.append(uname)
                    if eq1 or eq2:
                        combined_eq: List[str] = []
                        for x in eq1 + eq2:
                            if x not in combined_eq:
                                combined_eq.append(x)
                        unit_builds[uname] = combined_eq
                    if h1 or h2:
                        combined_h: List[str] = []
                        for x in h1 + h2:
                            if x not in combined_h:
                                combined_h.append(x)
                        protagonist_halos[uname] = combined_h

                    # Strict Main-Plan carry priority (NO rarity/cost inflation!):
                    #   1) Official Main-Plan `is_carry` flag FIRST
                    #   2) Frontline BEFORE Backline
                    #   3) Leftmost slot index FIRST (0, 1, 2, 3...)
                    carry_candidates.append(
                        (0 if is_carry else 1, 0 if is_front else 1, zone_slot_idx, uname)
                    )
                zone_slot_idx += 1

        phases[st_key] = PhaseRoster(
            target_pop=max(3, len(front_names) + len(back_names)),
            frontline=front_names,
            backline=back_names,
        )

    # Ensure early/mid/late all exist even if a guide omitted early/mid
    if "late" not in phases:
        phases["late"] = PhaseRoster(target_pop=8, frontline=all_units_seen[:4], backline=all_units_seen[4:8])
    if "mid" not in phases:
        phases["mid"] = phases["late"]
    if "early" not in phases:
        phases["early"] = phases["mid"]

    carry_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    carry_priority: List[str] = []
    for _cflag, _zflag, _sidx, uname in carry_candidates:
        if uname not in carry_priority:
            carry_priority.append(uname)
    carry_priority = carry_priority[:4]

    # Collect fallback halos from top carries + universal S-tier halos
    fallback_halos: List[str] = []
    for c_name in carry_priority:
        for h in protagonist_halos.get(c_name, []):
            if h not in fallback_halos:
                fallback_halos.append(h)
    for h in ("遇强则强", "枯海行者", "速度专家", "三项冠军", "如履添翼", "自我拷贝"):
        if h not in fallback_halos:
            fallback_halos.append(h)
    protagonist_halos["_fallback"] = fallback_halos

    # Equipment priorities from live guide + hero builds
    basic_priority = [
        (e.get("name") or "").strip()
        for e in (td.get("order_basic") or [])
        if e and e.get("name")
    ]
    advanced_priority = [
        (e.get("name") or "").strip()
        for e in (td.get("order_compose") or [])
        if e and e.get("name")
    ]
    for c_name in carry_priority:
        for eq in unit_builds.get(c_name, []):
            if eq not in advanced_priority:
                advanced_priority.append(eq)
    if not basic_priority:
        basic_priority = ["幸运星", "折叠小刀", "轮滑鞋", "光能电池", "和平手枪", "以太钻头"]
    if not advanced_priority:
        advanced_priority = ["永动机", "高周波电锯", "火力风暴潮", "反重力皮靴", "武器大师", "胜利之旗"]

    # Preferred strategies & environments
    preferred_strategies: List[str] = []
    for aug in (td.get("first_fight_augments") or []) + (td.get("second_fight_augments") or []):
        nm = (aug.get("name") or "").strip() if aug else ""
        if nm and nm not in preferred_strategies:
            preferred_strategies.append(nm)
    for default_st in ("榜样的力量", "本金充裕", "长期主义", "固定理财", "免费午餐", "利息", "扩充团队"):
        if default_st not in preferred_strategies:
            preferred_strategies.append(default_st)

    preferred_environments: List[str] = []
    for p in td.get("portals") or []:
        nm = (p.get("name") or "").strip() if p else ""
        if nm and nm not in preferred_environments:
            preferred_environments.append(nm)
    for default_env in ("长线利好", "轮岗", "人才下沉", "经济过热", "增发货币"):
        if default_env not in preferred_environments:
            preferred_environments.append(default_env)

    # Infer preferred bonds from live game_config role_bonds + title 【...】
    bond_counts: Dict[str, int] = {}
    if game_config and game_config.role_bonds:
        for uname in phases["late"].all_units:
            for b in game_config.role_bonds.get(uname, []):
                bond_counts[b] = bond_counts.get(b, 0) + 1
    # Boost bonds explicitly mentioned inside title brackets 【6欢愉5幻月游戏】
    bracket_m = re.search(r"【([^】]+)】", title)
    if bracket_m:
        for seg in re.split(r"\d+", bracket_m.group(1)):
            seg = seg.strip()
            if len(seg) >= 2:
                bond_counts[seg] = bond_counts.get(seg, 0) + 10
    preferred_bonds = [b for b, _cnt in sorted(bond_counts.items(), key=lambda kv: kv[1], reverse=True)][:6]

    labels = [
        (lb.get("text") or lb.get("name") or "").strip()
        for lb in (td.get("labels") or [])
        if lb and (lb.get("text") or lb.get("name"))
    ]
    top_carry = carry_priority[0] if carry_priority else ""
    primary_carry_cost = 0
    if top_carry:
        if game_config and top_carry in game_config.role_rarities:
            primary_carry_cost = game_config.role_rarities[top_carry]
        elif top_carry in role_rarities_local:
            primary_carry_cost = role_rarities_local[top_carry]

    pace, economy = _infer_pace_and_economy(
        labels, three_star_targets, primary_carry_cost=primary_carry_cost
    )

    return TeamConfig(
        id=f"live_{lid}",
        name=title,
        source_id=lid,
        strategy_code=str(td.get("share_code") or ""),
        pace=pace,
        description=(lineup.get("description") or "").strip() or f"来自官方攻略广场（作者: {lineup.get('nickname', '')}）",
        economy=economy,
        phases=phases,
        unit_aliases=_build_unit_aliases(all_units_seen),
        carry_priority=carry_priority,
        preferred_bonds=preferred_bonds,
        protagonist_halos=protagonist_halos,
        equipment=TeamEquipmentConfig(
            basic_priority=basic_priority,
            advanced_priority=advanced_priority,
            unit_builds=unit_builds,
        ),
        preferred_strategies=preferred_strategies,
        preferred_environments=preferred_environments,
    )


def _lineup_item_to_summary(it: Dict[str, Any]) -> LiveLineupSummary:
    lid = str(it.get("id") or "").strip()
    inter = (it.get("game_data") or {}).get("interact") or {}
    fav = int(inter.get("favour") or it.get("favour_count") or 0)
    like = int(inter.get("like") or it.get("like_count") or 0)
    td = it.get("tourn_detail") or {}
    labels = [
        (lb.get("text") or lb.get("name") or "").strip()
        for lb in (td.get("labels") or [])
        if lb and (lb.get("text") or lb.get("name"))
    ]
    return LiveLineupSummary(
        id=lid,
        title=(it.get("title") or "").strip() or f"攻略广场方案 {lid[:6]}",
        author=(it.get("nickname") or "").strip(),
        favour_count=fav,
        like_count=like,
        pace_labels=labels,
        version=str(td.get("rpg_game_big_version") or ""),
        share_code=str(td.get("share_code") or ""),
        raw_item=it,
    )


def parse_lineup_spec(raw: str) -> Tuple[str, str]:
    """
    Parse user-supplied Strategy Square input into (kind, value):
      - ('id', '<24-hex>')         e.g. full URL '...#/lineup/6ae2e8a44dedc0ec578a8fb5', 'live:<id>', or bare ID
      - ('rank', '<int>')          e.g. '12', '#12', 'live:12'
      - ('share_code', '<code>')   e.g. '##Hjs0Zv...=##' or bare base64 share code
      - ('keyword', '<text>')      e.g. '遐蝶', '流萤'
    """
    s = (raw or "").strip()
    if not s:
        raise ValueError("请输入攻略网址、24位编号、##攻略码##、排名序号或阵容关键词")

    # 1. URL containing /lineup/<hex_id>
    m_url = re.search(r"/lineup/([0-9a-fA-F]{16,32})", s)
    if m_url:
        return ("id", m_url.group(1).lower())

    # 2. Wrapped share code ##...##
    m_code = re.search(r"##\s*([A-Za-z0-9+/=_-]{16,80})\s*##", s)
    if m_code:
        return ("share_code", m_code.group(1))

    # 3. Prefix live:... or #...
    s_clean = s
    if s_clean.lower().startswith("live:"):
        s_clean = s_clean.split(":", 1)[1].strip()
    elif s_clean.startswith("#") and s_clean[1:].strip().isdigit():
        s_clean = s_clean[1:].strip()

    if s_clean.isdigit():
        rank = int(s_clean)
        if 1 <= rank <= 200:
            return ("rank", str(rank))

    if re.fullmatch(r"[0-9a-fA-F]{16,32}", s_clean):
        return ("id", s_clean.lower())

    if re.fullmatch(r"[A-Za-z0-9+/=_-]{24,80}", s_clean) and (
        s_clean.endswith("=") or "/" in s_clean or "+" in s_clean
    ):
        return ("share_code", s_clean)

    return ("keyword", s)


def fetch_lineup_summary_and_config(
    lineup_id: str,
    game_config: Optional[LiveGameConfig] = None,
    timeout: float = 10.0,
) -> Tuple[LiveLineupSummary, TeamConfig]:
    """Fetch full live lineup detail by ID and return both LiveLineupSummary and validated TeamConfig."""
    resp = _http_get_json(f"/game/lineup/detail?id={lineup_id}&game=hkrpg", timeout=timeout)
    if resp.get("retcode") != 0:
        raise RuntimeError(f"攻略广场详情接口返回错误: {resp.get('retcode')} {resp.get('message')}")
    lineup = (resp.get("data") or {}).get("lineup")
    if not lineup:
        raise RuntimeError(f"未找到编号为「{lineup_id}」的攻略方案")
    summary = _lineup_item_to_summary(lineup)
    cfg = lineup_to_team_config(lineup, game_config=game_config)
    return summary, cfg


def resolve_custom_strategy_square_input(
    raw_input: str,
    game_config: Optional[LiveGameConfig] = None,
    cached_summaries: Optional[List[LiveLineupSummary]] = None,
    timeout: float = 10.0,
) -> Tuple[LiveLineupSummary, TeamConfig]:
    """
    Resolve ANY user input (URL / 24-char ID / rank #N / ##share_code## / keyword)
    against the live Miyoushe Strategy Square and return (LiveLineupSummary, TeamConfig).
    """
    kind, val = parse_lineup_spec(raw_input)

    if kind == "id":
        return fetch_lineup_summary_and_config(val, game_config=game_config, timeout=timeout)

    # Search existing cached summaries first, then scan live Strategy Square pages if needed
    pool = list(cached_summaries or [])
    if kind == "rank":
        rank = int(val)
        if rank > len(pool):
            pages_needed = max(3, min(10, (rank + 19) // 20 + 1))
            pool = fetch_top_live_lineups(top_n=max(rank, 20), max_pages=pages_needed, timeout=timeout)
        if 1 <= rank <= len(pool):
            chosen = pool[rank - 1]
            try:
                return fetch_lineup_summary_and_config(chosen.id, game_config=game_config, timeout=timeout)
            except Exception:
                return chosen, lineup_to_team_config(chosen.raw_item, game_config=game_config)
        raise RuntimeError(f"排名序号 #{rank} 超出范围（当前可查询 1..{len(pool)}）")

    if kind == "share_code":
        target = next((s for s in pool if s.share_code == val), None)
        if target is None:
            pool = fetch_top_live_lineups(top_n=200, max_pages=10, timeout=timeout)
            target = next((s for s in pool if s.share_code == val), None)
        if target is None:
            raise RuntimeError(
                "未在前 200 条热门攻略中匹配到该攻略码；建议直接复制攻略广场网页链接（含 #/lineup/编号）导入！"
            )
        try:
            return fetch_lineup_summary_and_config(target.id, game_config=game_config, timeout=timeout)
        except Exception:
            return target, lineup_to_team_config(target.raw_item, game_config=game_config)

    # kind == "keyword": match title/author/raw role names in Top 120, highest favorites first
    kw_low = val.lower()

    def _matches_kw(s: LiveLineupSummary) -> bool:
        if kw_low in s.title.lower() or kw_low in s.author.lower():
            return True
        return kw_low in json.dumps(s.raw_item, ensure_ascii=False).lower()

    hits = [s for s in pool if _matches_kw(s)]
    if not hits:
        pool = fetch_top_live_lineups(top_n=120, max_pages=6, timeout=timeout)
        hits = [s for s in pool if _matches_kw(s)]
    if not hits:
        raise RuntimeError(f"攻略广场中未找到包含「{val}」的方案，可直接粘贴该攻略的网页链接或 24 位编号！")
    chosen = hits[0]
    try:
        return fetch_lineup_summary_and_config(chosen.id, game_config=game_config, timeout=timeout)
    except Exception:
        return chosen, lineup_to_team_config(chosen.raw_item, game_config=game_config)


def fetch_lineup_team_config(
    lineup_id: str,
    game_config: Optional[LiveGameConfig] = None,
    timeout: float = 10.0,
) -> TeamConfig:
    """Fetch full live lineup detail by ID from Miyoushe Strategy Square and convert to TeamConfig."""
    _summary, cfg = fetch_lineup_summary_and_config(lineup_id, game_config=game_config, timeout=timeout)
    return cfg


def merge_live_recipes(book: EquipmentRecipeBook, game_config: LiveGameConfig) -> int:
    """Merge live official basic items & synthesis recipes into EquipmentRecipeBook without losing local protections."""
    added = 0
    for item in game_config.basic_items:
        if item not in book.basic_items:
            book.basic_items.append(item)
    for result_name, pair in game_config.recipes.items():
        if result_name not in book.recipes:
            book.recipes[result_name] = list(pair)
            added += 1
    return added
