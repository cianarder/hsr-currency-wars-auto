from __future__ import annotations

import logging
import re
from typing import Iterable, List, Optional, Tuple

import numpy as np

from cw_auto.models import TextDetection

logger = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[\s·•・\.\-_—\[\]【】「」『』\(\)（）:：,，!！?？★☆]+")


def normalize_zh(text: str) -> str:
    """Normalize Chinese/ASCII text for resilient OCR fuzzy matching."""
    return _PUNCT_RE.sub("", text).lower()


class OcrEngine:
    """Thin wrapper over RapidOCR (ONNX Runtime) with ROI offset translation."""

    def __init__(self, engine: Optional[object] = None) -> None:
        self._engine = engine

    def _ensure_engine(self) -> object:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            use_dml = False
            try:
                import onnxruntime as ort

                providers = ort.get_available_providers()
                use_dml = "DmlExecutionProvider" in providers
            except Exception:
                use_dml = False

            if use_dml:
                logger.info("正在初始化本地 RapidOCR (GPU DirectML 加速模式，关闭多余角度分类)...")
                try:
                    self._engine = RapidOCR(
                        use_cls=False,
                        det_use_dml=True,
                        rec_use_dml=True,
                        cls_use_dml=False,
                    )
                    logger.info("RapidOCR GPU (DirectML) 加速已成功启用！")
                except Exception as exc:
                    logger.warning("RapidOCR DirectML 初始化失败，自动回退 CPU 极速模式: %s", exc)
                    self._engine = RapidOCR(use_cls=False, intra_op_num_threads=4)
            else:
                logger.info("正在初始化本地 RapidOCR (ONNX CPU 极速模式)...")
                self._engine = RapidOCR(use_cls=False, intra_op_num_threads=4)
        return self._engine

    def detect(
        self,
        frame_bgr: np.ndarray,
        roi_px: Optional[Tuple[int, int, int, int]] = None,
        min_conf: float = 0.45,
    ) -> List[TextDetection]:
        h, w = frame_bgr.shape[:2]
        offset_x, offset_y = 0, 0
        crop = frame_bgr
        if roi_px is not None:
            x1, y1, x2, y2 = roi_px
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                return []
            crop = frame_bgr[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1

        engine = self._ensure_engine()
        result, _elapse = engine(crop)
        if not result:
            return []

        detections: List[TextDetection] = []
        for item in result:
            # item = [box_points, text, score]
            box_pts, text, score = item[0], str(item[1]), float(item[2])
            if score < min_conf or not text.strip():
                continue
            xs = [int(round(p[0])) + offset_x for p in box_pts]
            ys = [int(round(p[1])) + offset_y for p in box_pts]
            detections.append(
                TextDetection(
                    text=text.strip(),
                    confidence=score,
                    bbox_px=(min(xs), min(ys), max(xs), max(ys)),
                    frame_width=w,
                    frame_height=h,
                )
            )
        return detections

    @staticmethod
    def find_first(
        detections: Iterable[TextDetection],
        keywords: Iterable[str],
    ) -> Optional[TextDetection]:
        norm_kws = [normalize_zh(k) for k in keywords if k]
        for det in detections:
            nt = normalize_zh(det.text)
            for kw in norm_kws:
                if kw and kw in nt:
                    return det
        return None

    @staticmethod
    def find_all(
        detections: Iterable[TextDetection],
        keywords: Iterable[str],
    ) -> List[TextDetection]:
        norm_kws = [normalize_zh(k) for k in keywords if k]
        matches: List[TextDetection] = []
        for det in detections:
            nt = normalize_zh(det.text)
            if any(kw and kw in nt for kw in norm_kws):
                matches.append(det)
        return matches
