from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from cw_auto.models import (
    EquipmentRecipeBook,
    LayoutConfig,
    SettingsConfig,
    TeamConfig,
)
from cw_auto.strategy_square import (
    LiveGameConfig,
    LiveLineupSummary,
    fetch_lineup_team_config,
    fetch_live_game_config,
    fetch_top_live_lineups,
    lineup_to_team_config,
    merge_live_recipes,
    resolve_custom_strategy_square_input,
)

logger = logging.getLogger(__name__)


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


def save_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)


class ConfigBundle:
    """Loads local runtime/layout configs and dynamically syncs Top 10 plans from Miyoushe Strategy Square."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or get_project_root()
        self.config_dir = self.root / "config"
        self.settings: SettingsConfig = SettingsConfig.model_validate(
            load_yaml(self.config_dir / "settings.yaml")
        )
        self.layout: LayoutConfig = LayoutConfig.model_validate(
            load_yaml(self.config_dir / "layout_1600x900.yaml")
        )
        self.recipes: EquipmentRecipeBook = EquipmentRecipeBook.model_validate(
            load_yaml(self.config_dir / "equipment_recipes.yaml")
        )
        # Runtime cache of resolved live Strategy Square TeamConfigs (no static local preset YAML files)
        self.teams: Dict[str, TeamConfig] = {}
        self.live_game_config: Optional[LiveGameConfig] = None
        self.live_lineups: List[LiveLineupSummary] = []

    def sync_live_strategy_square(self, top_n: int = 10, timeout: float = 10.0) -> List[LiveLineupSummary]:
        """
        Query the official Miyoushe Strategy Square live, merge official equipment recipes,
        and return the Top N lineups ranked by favorites & likes.
        """
        try:
            self.live_game_config = fetch_live_game_config(timeout=timeout)
            added = merge_live_recipes(self.recipes, self.live_game_config)
            logger.info(
                "已同步攻略广场实时游戏配置 (S%s v%s): %d 位角色羁绊, 新增 %d 条装备配方",
                self.live_game_config.season_id,
                self.live_game_config.version,
                len(self.live_game_config.role_bonds),
                added,
            )
        except Exception as exc:
            logger.warning("同步攻略广场实时配置失败（继续使用本地配方）: %s", exc)

        summaries = fetch_top_live_lineups(top_n=top_n, max_pages=3, timeout=timeout)
        self.live_lineups = summaries
        return summaries

    def resolve_live_team(self, summary: LiveLineupSummary, timeout: float = 10.0) -> TeamConfig:
        """Convert a LiveLineupSummary into a full TeamConfig (fetching full detail if needed) and cache it."""
        if summary.team_id in self.teams:
            return self.teams[summary.team_id]
        try:
            cfg = fetch_lineup_team_config(summary.id, game_config=self.live_game_config, timeout=timeout)
        except Exception as exc:
            logger.warning("拉取方案详情失败，尝试从列表快照解析 (%s): %s", summary.title, exc)
            cfg = lineup_to_team_config(summary.raw_item, game_config=self.live_game_config)
        self.teams[cfg.id] = cfg
        return cfg

    def load_custom_live_plan(
        self, raw_input: str, timeout: float = 10.0
    ) -> tuple[LiveLineupSummary, TeamConfig]:
        """Resolve any Strategy Square URL / ID / ##share_code## / rank / keyword and cache its TeamConfig."""
        if self.live_game_config is None:
            try:
                self.live_game_config = fetch_live_game_config(timeout=timeout)
                merge_live_recipes(self.recipes, self.live_game_config)
            except Exception as exc:
                logger.warning("同步攻略广场实时配置失败（继续使用本地配方）: %s", exc)
        summary, cfg = resolve_custom_strategy_square_input(
            raw_input,
            game_config=self.live_game_config,
            cached_summaries=self.live_lineups,
            timeout=timeout,
        )
        self.teams[cfg.id] = cfg
        return summary, cfg

    def get_team(self, team_id: str | None = None) -> TeamConfig:
        target = team_id or self.settings.runtime.default_team
        if target in self.teams:
            return self.teams[target]

        # Support live Strategy Square selectors: "live:1".."live:10" or "live:<lineup_id>"
        if target.startswith("live:"):
            spec = target.split(":", 1)[1].strip()
            if spec.isdigit():
                rank = int(spec)
                if not self.live_lineups:
                    self.sync_live_strategy_square(top_n=max(10, rank))
                if 1 <= rank <= len(self.live_lineups):
                    return self.resolve_live_team(self.live_lineups[rank - 1])
                raise KeyError(f"Live Strategy Square rank #{rank} out of range (1..{len(self.live_lineups)})")
            if self.live_game_config is None:
                try:
                    self.live_game_config = fetch_live_game_config()
                    merge_live_recipes(self.recipes, self.live_game_config)
                except Exception:
                    pass
            cfg = fetch_lineup_team_config(spec, game_config=self.live_game_config)
            self.teams[cfg.id] = cfg
            return cfg

        # Match a loaded live_lineups summary by its team_id ("live_xxxxxxxx")
        for s in self.live_lineups:
            if s.team_id == target:
                return self.resolve_live_team(s)

        raise KeyError(
            f"Unknown live team '{target}'. Use 'live:1'..'live:10' or 'live:<lineup_id>' from Strategy Square."
        )

    def save_layout(self, layout: LayoutConfig) -> Path:
        out_path = self.config_dir / "layout_1600x900.yaml"
        save_yaml(out_path, layout.model_dump())
        self.layout = layout
        return out_path

    def load_gui_state(self) -> Dict[str, Any]:
        """Load persisted GUI user preferences (config/gui_state.json), returning empty dict if absent."""
        path = self.config_dir / "gui_state.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("读取 GUI 配置状态失败，使用默认值: %s", exc)
            return {}

    def save_gui_state(self, state: Dict[str, Any]) -> Path:
        """Persist current GUI user preferences to config/gui_state.json."""
        path = self.config_dir / "gui_state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
