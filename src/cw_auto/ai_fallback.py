from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import cv2
import numpy as np

from cw_auto.models import AIFallbackConfig, GameSnapshot, ScreenState
from cw_auto.ocr_engine import normalize_zh
from cw_auto.rule_engine import ScreenRuleEngine

logger = logging.getLogger(__name__)

_DANGEROUS_CLICK_KEYWORDS: Tuple[str, ...] = (
    "放弃并结算",
    "中断挑战",
    "放弃挑战",
    "退出博弈",
    "返回登录",
    "退出游戏",
)

_GENERIC_KEYWORDS: set[str] = {
    "确认",
    "确定",
    "取消",
    "返回",
    "继续",
    "关闭",
    "商店",
    "出战",
    "刷新",
    "购买经验",
    "备战阶段",
    "前台区域",
    "后台区域",
    "详情",
    "推荐",
}


@dataclass
class AIActionDecision:
    """Validated recovery action returned by the VLM advisor or a locally learned rule."""

    action: str  # "click" | "drag" | "press_key" | "wait"
    x: Optional[float] = None
    y: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    key: Optional[str] = None
    reason: str = ""
    rule_keywords: List[str] = field(default_factory=list)
    source: str = "ai"  # "ai" | "learned_rule"


@dataclass
class _PendingVerification:
    incident_json_path: Path
    before_thumb: np.ndarray
    before_state: ScreenState
    decision: AIActionDecision
    frames_waited: int = 0


class AIFallbackAdvisor:
    """
    On-demand multimodal AI fallback for Currency Wars stalls:
      - Uses OpenAI-compatible /chat/completions (default: DeepSeek V4.1 Flash `deepseek-flash`).
      - Invoked ONLY when local OCR/FSM stalls (UNKNOWN timeout or static repeated-action loop).
      - Automatically saves incident bundles to `data/ai_incidents/` for post-run code patching.
      - Automatically verifies whether the AI action unstuck the screen and caches safe modal
        rules in `config/ai_learned_rules.json` so repeat encounters resolve locally in 0ms!
    """

    def __init__(
        self,
        config: AIFallbackConfig,
        project_root: Path,
        rule_engine: Optional[ScreenRuleEngine] = None,
    ) -> None:
        self.config = config
        self.project_root = project_root
        self.rule_engine = rule_engine or ScreenRuleEngine(project_root / "config" / "screen_rules.json")
        self.rules_path = self.rule_engine.rules_path
        self.incidents_dir = project_root / "data" / "ai_incidents"
        self._last_call_ts: float = 0.0
        self._pending: Optional[_PendingVerification] = None

    @property
    def effective_api_key(self) -> str:
        return (self.config.api_key or "").strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()

    @property
    def is_ready(self) -> bool:
        return bool(self.config.enabled and self.effective_api_key and self.config.api_base.strip())

    def cooldown_ready(self, now: Optional[float] = None) -> bool:
        ts = now if now is not None else time.monotonic()
        return (ts - self._last_call_ts) >= max(1.0, float(self.config.cooldown_seconds))

    # ---------------------------
    # Unified Hot-Reloadable Rule Self-Healing (`config/screen_rules.json`)
    # ---------------------------

    def match_learned_rule(self, snap: GameSnapshot) -> Optional[AIActionDecision]:
        """Match current screen against AI-learned rules in the unified `config/screen_rules.json` (0ms, 0 API cost)."""
        rule = self.rule_engine.match(snap, allow_builtin=False, allow_ai=True)
        if rule is None:
            return None
        dec = AIActionDecision(
            action=rule.action,
            x=rule.x,
            y=rule.y,
            x2=rule.x2,
            y2=rule.y2,
            key=rule.key,
            reason=f"命中统一规则库({rule.id}): {rule.reason}",
            rule_keywords=list(rule.match_all or rule.match_any),
            source="learned_rule",
        )
        return self._validate_decision(dec, snap)

    def verify_pending_outcome(self, frame_bgr: np.ndarray, snap: GameSnapshot) -> Optional[str]:
        """Verify on subsequent frames whether the last AI recovery action successfully unstuck the screen."""
        if self._pending is None:
            return None
        pend = self._pending
        pend.frames_waited += 1
        cur_thumb = self._make_thumb(frame_bgr)
        diff = float(np.mean(np.abs(cur_thumb.astype(float) - pend.before_thumb.astype(float))))
        state_changed = snap.state != pend.before_state and snap.state != ScreenState.UNKNOWN
        succeeded = state_changed or diff >= 10.0

        if not succeeded and pend.frames_waited < 2:
            return None

        self._pending = None
        # Update saved incident JSON with verification result
        try:
            if pend.incident_json_path.exists():
                payload = json.loads(pend.incident_json_path.read_text(encoding="utf-8"))
                payload["verified_success"] = succeeded
                payload["post_state"] = snap.state.value
                payload["post_frame_diff"] = round(diff, 2)
                pend.incident_json_path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        except Exception as exc:
            logger.debug("更新 AI 卡点记录失败: %s", exc)

        if (
            succeeded
            and self.config.auto_learn_rules
            and pend.decision.source == "ai"
            and pend.decision.action in ("click", "press_key")
            and pend.before_state not in (ScreenState.PREP_PHASE, ScreenState.BATTLE)
        ):
            clean_kws = [
                str(k).strip()
                for k in pend.decision.rule_keywords
                if 2 <= len(normalize_zh(str(k))) <= 12 and normalize_zh(str(k)) not in _GENERIC_KEYWORDS
            ]
            if len(clean_kws) >= 2:
                saved_rule = self.rule_engine.upsert_ai_rule(
                    clean_kws[:3],
                    action=pend.decision.action,
                    x=pend.decision.x,
                    y=pend.decision.y,
                    key=pend.decision.key,
                    reason=pend.decision.reason,
                )
                return (
                    f"AI托底验证成功，已自动热写入统一规则库 {self.rules_path.name} "
                    f"[{saved_rule.id}: {', '.join(clean_kws[:2])}]（下帧立即生效，不再调AI）"
                )
        return None

    # ---------------------------
    # Live VLM Call (DeepSeek Flash / OpenAI-Compatible)
    # ---------------------------

    @staticmethod
    def _make_thumb(frame_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(cv2.resize(frame_bgr, (160, 90)), cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _encode_jpeg_data_url(frame_bgr: np.ndarray, max_width: int = 960, quality: int = 78) -> str:
        h, w = frame_bgr.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            resized = cv2.resize(frame_bgr, (max_width, max(1, int(round(h * scale)))))
        else:
            resized = frame_bgr
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def _build_endpoint(self) -> str:
        base = self.config.api_base.strip().rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _post_chat(self, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        url = self._build_endpoint()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.effective_api_key}",
            "User-Agent": "StarRail-CW-Auto/1.0",
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.config.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
        except Exception as exc:
            raise RuntimeError(f"请求失败: {exc}") from exc

    def test_connection(self) -> Tuple[bool, str]:
        """Lightweight multimodal connectivity check for the GUI '测试连接' button."""
        if not self.effective_api_key:
            return False, "请先填写 API Key（或设置环境变量 DEEPSEEK_API_KEY）。"
        req_model = self.config.model.strip() or "deepseek-flash"
        probe_img = np.full((32, 32, 3), (60, 180, 90), dtype=np.uint8)
        probe_url = self._encode_jpeg_data_url(probe_img, max_width=32, quality=70)
        payload: Dict[str, Any] = {
            "model": req_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "收到图片请仅回复 OK"},
                        {"type": "image_url", "image_url": {"url": probe_url}},
                    ],
                },
            ],
            "max_tokens": 256,
            "temperature": 0.0,
        }
        if "deepseek" in req_model.lower():
            payload["reasoning_effort"] = "none"
        try:
            t0 = time.monotonic()
            data = self._post_chat(payload, timeout=15.0)
            elapsed = time.monotonic() - t0
            actual_model = str(data.get("model") or req_model)
            reply = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            return (
                True,
                f"多模态识图连接成功！\n请求模型: {req_model}\n服务端实际返回模型: {actual_model}\n耗时: {elapsed:.2f}s | 回复: {reply or 'OK'}",
            )
        except Exception as exc:
            return False, f"连接失败（模型={req_model}）：{exc}"

    def advise(
        self,
        frame_bgr: np.ndarray,
        snap: GameSnapshot,
        recent_actions: List[str],
        team_summary: str,
        stall_reason: str,
    ) -> Optional[AIActionDecision]:
        """Ask the VLM how to recover from a stall, validate safety, and persist incident diagnostics."""
        if not self.is_ready:
            return None
        self._last_call_ts = time.monotonic()

        ocr_lines = [
            f"- 「{d.text}」 @ ({d.center_norm[0]:.3f}, {d.center_norm[1]:.3f})"
            for d in snap.raw_texts[:45]
            if d.text.strip()
        ]
        system_prompt = (
            "你是《崩坏：星穹铁道》常驻模式「货币战争·入画奇航」全自动托管程序的安全卡点脱困专家。\n"
            "当前本地状态机遇到了卡点（未知特殊弹窗/奇遇/多选/按钮遮挡/过场动画等），需要你根据截图与OCR坐标给出下一步【单个原子脱困操作】。\n"
            "严格规则：\n"
            "1. 坐标全部使用 [0.0, 1.0] 归一化比例（左上角 0,0，右下角 1,1），优先直接采用下方 OCR 给出的精确按钮中心坐标。\n"
            "2. 严禁点击“放弃并结算 / 中断挑战 / 退出博弈 / 退出游戏”等导致中途退赛的按钮（除非画面明确是对局最终结算页）。\n"
            "3. 若画面只是加载/过场/大招动画，返回 action=\"wait\"。\n"
            "4. 若是普通说明/详情/遮挡弹窗，优先点击关闭按钮或返回 action=\"press_key\", key=\"ESC\"。\n"
            "5. 若是特殊弹窗（奇遇伙伴、泡泡狼策略、茶歇、多选框、装备箱等），优先选择对当前阵容/经济/回血有利的选项，或点击确认。\n"
            "6. 仅输出纯 JSON，不要任何多余文字或 Markdown 代码块，格式如下：\n"
            '{"action":"click|drag|press_key|wait","x":0.5,"y":0.5,"x2":null,"y2":null,"key":null,'
            '"reason":"简短中文原因","rule_keywords":["弹窗独有标题词1","独有特征词2"]}'
        )
        user_text = (
            f"卡点原因：{stall_reason}\n"
            f"当前阵容：{team_summary}\n"
            f"识别状态：{snap.state.value} | 节点：{snap.stage_text or '-'} | "
            f"HP={snap.hp} | Gold={snap.gold} | Lv={snap.level} | 人口={snap.pop_current}/{snap.pop_max}\n"
            f"最近操作：\n" + ("\n".join(recent_actions[-6:]) or "无") + "\n"
            f"当前画面 OCR 文本与归一化坐标：\n" + ("\n".join(ocr_lines) or "（无OCR文本）")
        )
        data_url = self._encode_jpeg_data_url(frame_bgr)
        req_model = self.config.model.strip() or "deepseek-flash"
        payload: Dict[str, Any] = {
            "model": req_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            # deepseek-flash enables thinking by default and counts reasoning_content toward max_tokens;
            # use low reasoning_effort + generous 2048 cap so JSON output is NEVER truncated mid-string!
            "max_tokens": 2048,
            "temperature": 0.1,
        }
        if "deepseek" in req_model.lower():
            payload["reasoning_effort"] = "low"

        logger.info("[AI托底] 触发卡点研判（%s），正在请求 %s...", stall_reason, req_model)
        raw_reply = ""
        decision: Optional[AIActionDecision] = None
        error_msg = ""
        try:
            resp = self._post_chat(payload)
            msg_obj = resp.get("choices", [{}])[0].get("message", {})
            raw_reply = (msg_obj.get("content") or "").strip()
            parsed = self._parse_decision_json(raw_reply)
            if parsed is not None:
                decision = self._validate_decision(parsed, snap)
                if decision is None:
                    error_msg = f"AI 建议未通过安全护栏校验（已拦截高危/越界操作）: {raw_reply[:120]}"
                    logger.warning("[AI托底] %s", error_msg)
            else:
                error_msg = f"AI 返回内容无法解析为有效 JSON: {raw_reply[:160]}"
                logger.warning("[AI托底] %s", error_msg)
        except Exception as exc:
            error_msg = str(exc)
            logger.warning("[AI托底] 接口调用失败: %s", exc)

        inc_path = self._save_incident(frame_bgr, snap, recent_actions, stall_reason, raw_reply, decision, error_msg)
        if decision is not None and decision.action != "wait":
            self._pending = _PendingVerification(
                incident_json_path=inc_path,
                before_thumb=self._make_thumb(frame_bgr),
                before_state=snap.state,
                decision=decision,
            )
        return decision

    @staticmethod
    def _parse_decision_json(raw_text: str) -> Optional[AIActionDecision]:
        if not raw_text:
            return None
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        act = str(obj.get("action", "")).strip().lower()
        if act not in ("click", "drag", "press_key", "wait"):
            return None

        def _opt_float(val: Any) -> Optional[float]:
            if val is None or val == "":
                return None
            try:
                return float(val)
            except Exception:
                return None

        kws = obj.get("rule_keywords")
        if not isinstance(kws, list):
            kws = []
        return AIActionDecision(
            action=act,
            x=_opt_float(obj.get("x")),
            y=_opt_float(obj.get("y")),
            x2=_opt_float(obj.get("x2")),
            y2=_opt_float(obj.get("y2")),
            key=(str(obj.get("key")).strip().upper() if obj.get("key") else None),
            reason=str(obj.get("reason", "")).strip()[:120],
            rule_keywords=[str(k).strip() for k in kws if str(k).strip()],
            source="ai",
        )

    @staticmethod
    def _validate_decision(decision: AIActionDecision, snap: GameSnapshot) -> Optional[AIActionDecision]:
        if decision.action == "wait":
            return decision
        if decision.action == "press_key":
            if decision.key not in ("ESC", "V", "SPACE", "ENTER", "F"):
                return None
            return decision
        if decision.action in ("click", "drag"):
            if decision.x is None or decision.y is None:
                return None
            if not (0.01 <= decision.x <= 0.99 and 0.01 <= decision.y <= 0.99):
                return None
            if decision.action == "drag":
                if decision.x2 is None or decision.y2 is None:
                    return None
                if not (0.01 <= decision.x2 <= 0.99 and 0.01 <= decision.y2 <= 0.99):
                    return None
            # Safety guardrail: NEVER click a dangerous surrender/quit button unless truly on SETTLEMENT!
            if snap.state != ScreenState.SETTLEMENT:
                px = decision.x * snap.frame_width
                py = decision.y * snap.frame_height
                for det in snap.raw_texts:
                    nt = normalize_zh(det.text)
                    if any(normalize_zh(bad) in nt for bad in _DANGEROUS_CLICK_KEYWORDS):
                        x1, y1, x2, y2 = det.bbox_px
                        if (x1 - 24) <= px <= (x2 + 24) and (y1 - 18) <= py <= (y2 + 18):
                            logger.warning("AI 托底安全护栏：拦截对高危按钮「%s」的点击建议！", det.text)
                            return None
            return decision
        return None

    def _save_incident(
        self,
        frame_bgr: np.ndarray,
        snap: GameSnapshot,
        recent_actions: List[str],
        stall_reason: str,
        raw_reply: str,
        decision: Optional[AIActionDecision],
        error_msg: str,
    ) -> Path:
        self.incidents_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        jpg_path = self.incidents_dir / f"incident_{stamp}.jpg"
        json_path = self.incidents_dir / f"incident_{stamp}.json"
        try:
            cv2.imwrite(str(jpg_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            record = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "stall_reason": stall_reason,
                "state": snap.state.value,
                "stage": snap.stage_text,
                "hp": snap.hp,
                "gold": snap.gold,
                "level": snap.level,
                "pop": [snap.pop_current, snap.pop_max],
                "recent_actions": recent_actions[-8:],
                "ocr_texts": [
                    {"text": d.text, "norm": [round(d.center_norm[0], 3), round(d.center_norm[1], 3)]}
                    for d in snap.raw_texts[:50]
                ],
                "model": self.config.model,
                "raw_reply": raw_reply[:600],
                "decision": (
                    {
                        "action": decision.action,
                        "x": decision.x,
                        "y": decision.y,
                        "x2": decision.x2,
                        "y2": decision.y2,
                        "key": decision.key,
                        "reason": decision.reason,
                        "rule_keywords": decision.rule_keywords,
                    }
                    if decision is not None
                    else None
                ),
                "error": error_msg,
                "verified_success": None,
                "image": jpg_path.name,
            }
            json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("写入 AI 卡点诊断包失败: %s", exc)
        return json_path
