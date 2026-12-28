from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from cw_auto.models import GameSnapshot, ScreenState
from cw_auto.ocr_engine import normalize_zh

logger = logging.getLogger(__name__)

# Protected exclusions automatically attached to every AI-learned rule so it can NEVER hijack normal prep/battle/settlement!
AI_RULE_DEFAULT_EXCLUDES: List[str] = [
    "备战阶段",
    "购买经验",
    "商店",
    "自动战斗",
    "总伤害",
    "对局结算",
]


@dataclass
class ScreenRule:
    """Unified declarative rule schema shared by built-in rules and AI-learned hot-reloaded rules."""

    id: str
    source: str = "builtin"  # "builtin" | "ai_learned" | "user"
    priority: int = 50
    enabled: bool = True
    match_all: List[str] = field(default_factory=list)
    match_any: List[str] = field(default_factory=list)
    exclude_any: List[str] = field(default_factory=list)
    action: str = "press_key"  # "press_key" | "click" | "click_text" | "click_blank" | "drag"
    key: Optional[str] = None
    x: Optional[float] = None
    y: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    click_text: Optional[str] = None
    reason: str = ""
    hit_count: int = 0
    consecutive_fails: int = 0
    updated_at: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScreenRule":
        def _opt_float(val: Any) -> Optional[float]:
            if val is None or val == "":
                return None
            try:
                return float(val)
            except Exception:
                return None

        return cls(
            id=str(data.get("id") or "").strip(),
            source=str(data.get("source") or "builtin").strip(),
            priority=int(data.get("priority", 50)),
            enabled=bool(data.get("enabled", True)),
            match_all=[str(x).strip() for x in (data.get("match_all") or []) if str(x).strip()],
            match_any=[str(x).strip() for x in (data.get("match_any") or []) if str(x).strip()],
            exclude_any=[str(x).strip() for x in (data.get("exclude_any") or []) if str(x).strip()],
            action=str(data.get("action") or "press_key").strip().lower(),
            key=(str(data.get("key")).strip().upper() if data.get("key") else None),
            x=_opt_float(data.get("x")),
            y=_opt_float(data.get("y")),
            x2=_opt_float(data.get("x2")),
            y2=_opt_float(data.get("y2")),
            click_text=(str(data.get("click_text")).strip() if data.get("click_text") else None),
            reason=str(data.get("reason") or "").strip(),
            hit_count=int(data.get("hit_count", 0)),
            consecutive_fails=int(data.get("consecutive_fails", 0)),
            updated_at=str(data.get("updated_at") or "").strip(),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "priority": self.priority,
            "enabled": self.enabled,
            "match_all": list(self.match_all),
            "match_any": list(self.match_any),
            "exclude_any": list(self.exclude_any),
            "action": self.action,
            "key": self.key,
            "x": self.x,
            "y": self.y,
            "x2": self.x2,
            "y2": self.y2,
            "click_text": self.click_text,
            "reason": self.reason,
            "hit_count": self.hit_count,
            "consecutive_fails": self.consecutive_fails,
            "updated_at": self.updated_at,
        }


@dataclass
class _PendingRuleVerify:
    rule_id: str
    before_thumb: np.ndarray
    before_state: ScreenState
    frames_waited: int = 0


class ScreenRuleEngine:
    """
    Unified hot-reloadable screen rule engine (`config/screen_rules.json`).
      - Built-in popup/overlay rules AND AI-learned recovery rules share one single JSON schema.
      - Checks file mtime_ns automatically on every match -> edits or AI rule writes hot-reload
        on the very next frame with zero restart!
      - Auto-disables any `ai_learned` rule that fails to change the screen 3 consecutive times
        so a bad learned rule can never deadlock the bot.
    """

    def __init__(self, rules_path: Path) -> None:
        self.rules_path = rules_path
        self._last_mtime_ns: int = -1
        self._rules: List[ScreenRule] = []
        self._pending_verify: Optional[_PendingRuleVerify] = None
        self.reload_if_changed(force=True)

    @property
    def rules(self) -> List[ScreenRule]:
        self.reload_if_changed()
        return list(self._rules)

    def reload_if_changed(self, force: bool = False) -> bool:
        """Hot-reload `config/screen_rules.json` whenever its modification timestamp changes."""
        if not self.rules_path.exists():
            if force:
                self._rules = []
                self._last_mtime_ns = -1
            return False
        try:
            st = self.rules_path.stat()
            mtime_ns = int(st.st_mtime_ns)
            if not force and mtime_ns == self._last_mtime_ns:
                return False
            raw = json.loads(self.rules_path.read_text(encoding="utf-8"))
            items = raw.get("rules", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            parsed: List[ScreenRule] = []
            for item in items:
                if isinstance(item, dict) and item.get("id"):
                    parsed.append(ScreenRule.from_dict(item))
            parsed.sort(key=lambda r: r.priority, reverse=True)
            self._rules = parsed
            self._last_mtime_ns = mtime_ns
            if not force:
                logger.info(
                    "♻ 统一规则库已热更新：%s（共 %d 条，启用 %d 条）",
                    self.rules_path.name,
                    len(self._rules),
                    sum(1 for r in self._rules if r.enabled),
                )
            return True
        except Exception as exc:
            logger.warning("读取统一规则库 %s 失败（保持旧规则继续运行）: %s", self.rules_path, exc)
            return False

    def save(self) -> None:
        """Persist rules atomically and update cached mtime so we don't trigger a redundant reload log."""
        self.rules_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "rules": [r.to_dict() for r in sorted(self._rules, key=lambda x: x.priority, reverse=True)],
        }
        tmp_path = self.rules_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self.rules_path)
        try:
            self._last_mtime_ns = int(self.rules_path.stat().st_mtime_ns)
        except Exception:
            pass

    def match(
        self,
        snap: GameSnapshot,
        *,
        allow_builtin: bool = True,
        allow_ai: bool = True,
    ) -> Optional[ScreenRule]:
        """Match the highest-priority enabled rule against current OCR detections (hot-reloads automatically)."""
        self.reload_if_changed()
        if not self._rules or not snap.raw_texts:
            return None
        norm_all = normalize_zh(" ".join(d.text for d in snap.raw_texts))
        if not norm_all:
            return None

        for rule in self._rules:
            if not rule.enabled:
                continue
            if rule.source == "builtin" and not allow_builtin:
                continue
            if rule.source == "ai_learned" and not allow_ai:
                continue
            if not rule.match_all and not rule.match_any:
                continue
            if rule.exclude_any and any(normalize_zh(ex) in norm_all for ex in rule.exclude_any):
                continue
            if rule.match_all and not all(normalize_zh(k) in norm_all for k in rule.match_all):
                continue
            if rule.match_any and not any(normalize_zh(k) in norm_all for k in rule.match_any):
                continue
            return rule
        return None

    def upsert_ai_rule(
        self,
        keywords: List[str],
        *,
        action: str,
        x: Optional[float] = None,
        y: Optional[float] = None,
        x2: Optional[float] = None,
        y2: Optional[float] = None,
        key: Optional[str] = None,
        click_text: Optional[str] = None,
        reason: str = "",
    ) -> ScreenRule:
        """
        Insert or update a verified AI-learned rule directly inside the unified `config/screen_rules.json`
        with automatic safety exclusions so it takes effect immediately on the very next frame!
        """
        self.reload_if_changed()
        norm_set = {normalize_zh(k) for k in keywords}
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Preserve safe exclusions so AI-learned modal rules never hijack normal gameplay screens
        excludes = [ex for ex in AI_RULE_DEFAULT_EXCLUDES if normalize_zh(ex) not in norm_set]

        for existing in self._rules:
            if existing.source != "ai_learned":
                continue
            if {normalize_zh(k) for k in existing.match_all} == norm_set:
                existing.action = action
                existing.x = x
                existing.y = y
                existing.x2 = x2
                existing.y2 = y2
                existing.key = key
                existing.click_text = click_text
                existing.reason = reason or existing.reason
                existing.exclude_any = excludes
                existing.enabled = True
                existing.consecutive_fails = 0
                existing.updated_at = now_str
                self.save()
                return existing

        rule_id = f"ai_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self._rules) + 1}"
        new_rule = ScreenRule(
            id=rule_id,
            source="ai_learned",
            priority=70,  # Below core built-in safety overlays (85..120), above generic fallback!
            enabled=True,
            match_all=list(keywords[:3]),
            match_any=[],
            exclude_any=excludes,
            action=action,
            key=key,
            x=x,
            y=y,
            x2=x2,
            y2=y2,
            click_text=click_text,
            reason=reason,
            hit_count=0,
            consecutive_fails=0,
            updated_at=now_str,
        )
        self._rules.append(new_rule)
        self._rules.sort(key=lambda r: r.priority, reverse=True)
        self.save()
        return new_rule

    def mark_rule_executed(
        self,
        rule: ScreenRule,
        frame_bgr: Optional[np.ndarray],
        snap: GameSnapshot,
    ) -> None:
        """Track execution of an AI-learned rule so consecutive ineffective hits auto-disable it."""
        if rule.source != "ai_learned" or frame_bgr is None:
            return
        thumb = cv2.cvtColor(cv2.resize(frame_bgr, (160, 90)), cv2.COLOR_BGR2GRAY)
        self._pending_verify = _PendingRuleVerify(
            rule_id=rule.id,
            before_thumb=thumb,
            before_state=snap.state,
        )

    def verify_last_rule_outcome(self, frame_bgr: np.ndarray, snap: GameSnapshot) -> Optional[str]:
        """Auto-circuit-breaker: disable an `ai_learned` rule if it fails to change the screen 3 times in a row."""
        if self._pending_verify is None:
            return None
        pend = self._pending_verify
        pend.frames_waited += 1
        cur_thumb = cv2.cvtColor(cv2.resize(frame_bgr, (160, 90)), cv2.COLOR_BGR2GRAY)
        diff = float(np.mean(np.abs(cur_thumb.astype(float) - pend.before_thumb.astype(float))))
        succeeded = (snap.state != pend.before_state and snap.state != ScreenState.UNKNOWN) or diff >= 10.0

        if not succeeded and pend.frames_waited < 2:
            return None

        self._pending_verify = None
        target = next((r for r in self._rules if r.id == pend.rule_id), None)
        if target is None:
            return None

        if succeeded:
            target.hit_count += 1
            target.consecutive_fails = 0
            self.save()
            return None

        target.consecutive_fails += 1
        if target.consecutive_fails >= 3:
            target.enabled = False
            self.save()
            return f"[统一规则库] AI规则「{target.id}」连续3次未脱困，已自动禁用并交回AI重新研判"
        self.save()
        return None
