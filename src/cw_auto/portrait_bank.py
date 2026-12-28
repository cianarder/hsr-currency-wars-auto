from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def extract_slot_portrait(
    frame_bgr: np.ndarray,
    center_norm: Tuple[float, float],
    size: int = 64,
) -> Optional[np.ndarray]:
    """
    Extract a normalized 64x64 inner-face portrait patch from a bench/frontline/backline card.
    Tightly excludes the top-right role badge, bottom cost bar, and bottom equip icons so the
    exact same character portrait matches 1:1 across bench, frontline, and backline.
    """
    if frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    cx, cy = center_norm
    x1 = max(0, int(round((cx - 0.018) * w)))
    x2 = min(w, int(round((cx + 0.014) * w)))
    y1 = max(0, int(round((cy - 0.032) * h)))
    y2 = min(h, int(round((cy + 0.022) * h)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    patch = frame_bgr[y1:y2, x1:x2]
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)


def detect_card_cost_tier(frame_bgr: np.ndarray, center_norm: Tuple[float, float]) -> int:
    """
    Estimate a board/bench unit's cost tier (1..5) from its card bottom/border rarity color:
      5 = gold/amber, 4 = purple/violet, 3 = blue/cyan, 2 = green/teal, 1 = white/grey.
    """
    if frame_bgr.size == 0:
        return 1
    h, w = frame_bgr.shape[:2]
    cx, cy = center_norm
    x1 = max(0, int(round((cx - 0.022) * w)))
    x2 = min(w, int(round((cx + 0.022) * w)))
    y1 = max(0, int(round((cy + 0.034) * h)))
    y2 = min(h, int(round((cy + 0.047) * h)))
    patch = frame_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return 1
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    gold_ratio = float(((hue >= 13) & (hue <= 32) & (sat >= 110) & (val >= 145)).mean())
    if gold_ratio >= 0.16:
        return 5
    purple_ratio = float(((hue >= 126) & (hue <= 162) & (sat >= 70) & (val >= 105)).mean())
    if purple_ratio >= 0.16:
        return 4
    blue_ratio = float(((hue >= 92) & (hue <= 125) & (sat >= 80) & (val >= 115)).mean())
    if blue_ratio >= 0.16:
        return 3
    green_ratio = float(((hue >= 42) & (hue <= 88) & (sat >= 70) & (val >= 105)).mean())
    if green_ratio >= 0.16:
        return 2
    return 1


def detect_card_star_tier(frame_bgr: np.ndarray, center_norm: Tuple[float, float]) -> int:
    """
    Estimate a bench/board unit's star tier (1..3) from its top-left/top-center star crest strip:
      3★ = strong bright golden-amber 3-star badge
      2★ = metallic silver-cyan/bright-blue 2-star crest
      1★ = default bronze/single star
    """
    if frame_bgr.size == 0:
        return 1
    h, w = frame_bgr.shape[:2]
    cx, cy = center_norm
    x1 = max(0, int(round((cx - 0.024) * w)))
    x2 = min(w, int(round((cx + 0.012) * w)))
    y1 = max(0, int(round((cy - 0.054) * h)))
    y2 = min(h, int(round((cy - 0.036) * h)))
    patch = frame_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return 1
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    gold_star_ratio = float(((hue >= 15) & (hue <= 34) & (sat >= 135) & (val >= 185)).mean())
    if gold_star_ratio >= 0.22:
        return 3
    silver_cyan_ratio = float(((hue >= 90) & (hue <= 125) & (sat >= 75) & (val >= 175)).mean())
    if silver_cyan_ratio >= 0.22:
        return 2
    return 1


def detect_unit_item_count(frame_bgr: np.ndarray, center_norm: Tuple[float, float]) -> int:
    """
    Count how many equipment icons (0..3) sit directly beneath an occupied board card.
    Verified on real 1600x900 frame_00141: empty purple arena floor has G_mean 69..98 (high B makes bright_mean ~145),
    whereas real equipped item squares have G_mean 134..157 -> strict G_mean >= 120.0 cleanly separates them!
    """
    if frame_bgr.size == 0:
        return 0
    h, w = frame_bgr.shape[:2]
    cx, cy = center_norm
    y1 = max(0, int(round((cy + 0.052) * h)))
    y2 = min(h, int(round((cy + 0.078) * h)))
    if y2 - y1 < 6:
        return 0
    count = 0
    for dx1, dx2 in ((-0.022, -0.008), (-0.007, 0.007), (0.008, 0.022)):
        x1 = max(0, int(round((cx + dx1) * w)))
        x2 = min(w, int(round((cx + dx2) * w)))
        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        green_mean = float(patch[:, :, 1].mean())
        if green_mean >= 120.0:
            count += 1
    return count


def compute_patch_signature(frame_bgr: np.ndarray, center_norm: Tuple[float, float]) -> Optional[np.ndarray]:
    """Compute a compact 16x16 grayscale fingerprint for change detection (e.g. equip_slot[0])."""
    if frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    cx, cy = center_norm
    x1 = max(0, int(round((cx - 0.018) * w)))
    x2 = min(w, int(round((cx + 0.018) * w)))
    y1 = max(0, int(round((cy - 0.025) * h)))
    y2 = min(h, int(round((cy + 0.025) * h)))
    patch = frame_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)


def _make_icon_feature(patch_bgr: np.ndarray, size: int = 48) -> Tuple[np.ndarray, np.ndarray]:
    """Convert an equipment icon crop into a normalized (48x48 BGR, HS histogram) tuple."""
    resized = cv2.resize(patch_bgr, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return resized, hist


def extract_equip_icon_patch(
    frame_bgr: np.ndarray,
    center_norm: Tuple[float, float],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract a normalized (48x48 BGR, HS hist) feature from a right-side bag equipment slot."""
    if frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    cx, cy = center_norm
    x1 = max(0, int(round((cx - 0.016) * w)))
    x2 = min(w, int(round((cx + 0.016) * w)))
    y1 = max(0, int(round((cy - 0.026) * h)))
    y2 = min(h, int(round((cy + 0.026) * h)))
    patch = frame_bgr[y1:y2, x1:x2]
    if patch.size == 0 or patch.shape[0] < 8 or patch.shape[1] < 8:
        return None
    return _make_icon_feature(patch)


def extract_official_recommend_icons(
    frame_bgr: np.ndarray,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Dynamically harvest ALL live in-game official recommended equipment icons (3 advanced + 6 basic)
    and secondary equipment icons (3 advanced + 6 basic) from a hero's opened '推荐' panel.
    Calibrated pixel-exact on real 1600x900 frame_00001_PREP_PHASE_raw.png; scales to any 16:9 window.
    """
    if frame_bgr.size == 0:
        return [], []
    h, w = frame_bgr.shape[:2]
    big_x_cols = [(0.507, 0.546), (0.578, 0.617), (0.649, 0.688)]
    sm_x_cols = [(0.550, 0.566), (0.621, 0.638), (0.692, 0.709)]

    def _harvest_row(
        big_y: Tuple[float, float],
        sm_y_top: Tuple[float, float],
        sm_y_bot: Tuple[float, float],
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        feats: List[Tuple[np.ndarray, np.ndarray]] = []
        for x1n, x2n in big_x_cols:
            crop = frame_bgr[int(big_y[0] * h) : int(big_y[1] * h), int(x1n * w) : int(x2n * w)]
            if crop.size > 0 and float(crop.std()) >= 20.0:
                feats.append(_make_icon_feature(crop))
        for x1n, x2n in sm_x_cols:
            for yn1, yn2 in (sm_y_top, sm_y_bot):
                crop = frame_bgr[int(yn1 * h) : int(yn2 * h), int(x1n * w) : int(x2n * w)]
                if crop.size > 0 and float(crop.std()) >= 18.0:
                    feats.append(_make_icon_feature(crop))
        return feats

    primary = _harvest_row((0.573, 0.642), (0.576, 0.604), (0.611, 0.640))
    secondary = _harvest_row((0.749, 0.818), (0.751, 0.780), (0.787, 0.816))
    return primary, secondary


def match_equip_against_official_recs(
    bag_feat: Optional[Tuple[np.ndarray, np.ndarray]],
    primary_feats: List[Tuple[np.ndarray, np.ndarray]],
    secondary_feats: List[Tuple[np.ndarray, np.ndarray]],
    min_score: float = 0.76,
) -> Tuple[Optional[str], float]:
    """
    Compare a bag item icon directly against a hero's live-harvested official '推荐装备' & '次选装备' icons.
    Verified on real 1600x900 frames: same icon = 0.968; different icons = 0.326..0.663!
    Returns ('primary', score), ('secondary', score), or (None, best_score).
    """
    if bag_feat is None:
        return None, 0.0

    def _best_sim(targets: List[Tuple[np.ndarray, np.ndarray]]) -> float:
        best = 0.0
        b_img, b_hist = bag_feat
        for t_img, t_hist in targets:
            res = cv2.matchTemplate(b_img, t_img[6:42, 6:42], cv2.TM_CCOEFF_NORMED)
            ncc = float(res.max()) if res.size else 0.0
            hc = float(cv2.compareHist(b_hist, t_hist, cv2.HISTCMP_CORREL))
            sc = 0.65 * ncc + 0.35 * hc
            if sc > best:
                best = sc
        return best

    p_score = _best_sim(primary_feats)
    s_score = _best_sim(secondary_feats)
    if p_score >= min_score and p_score >= s_score:
        return "primary", p_score
    if s_score >= min_score:
        return "secondary", s_score
    return None, max(p_score, s_score)


class OfficialRecCache:
    """
    Per-run temporary disk + memory cache for live-harvested in-game official recommended equipment icons.
    Persists under logs/run_cache/official_recs/ so mid-match restarts never re-click every hero's '推荐'
    panel, and automatically deletes the temp directory when the run ends or a new run starts.
    """

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = cache_dir
        self._store: Dict[str, Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]] = {}
        if self.cache_dir is not None:
            self._load()

    def __contains__(self, key: str) -> bool:
        return key in self._store

    def get(
        self, key: Optional[str]
    ) -> Optional[Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]]:
        if not key:
            return None
        return self._store.get(key)

    @staticmethod
    def _stem(key: str) -> str:
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]

    def _load(self) -> None:
        if self.cache_dir is None:
            return
        idx_path = self.cache_dir / "index.json"
        if not idx_path.exists():
            return
        try:
            meta: Dict[str, Dict[str, List[str]]] = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("读取本局官方推荐临时缓存失败: %s", exc)
            return
        loaded_keys = 0
        for key, entry in meta.items():
            p_feats: List[Tuple[np.ndarray, np.ndarray]] = []
            s_feats: List[Tuple[np.ndarray, np.ndarray]] = []
            for fn in entry.get("primary", []):
                img = cv2.imread(str(self.cache_dir / fn))
                if img is not None and img.size > 0:
                    p_feats.append(_make_icon_feature(img))
            for fn in entry.get("secondary", []):
                img = cv2.imread(str(self.cache_dir / fn))
                if img is not None and img.size > 0:
                    s_feats.append(_make_icon_feature(img))
            self._store[key] = (p_feats, s_feats)
            loaded_keys += 1
        if loaded_keys:
            logger.info("已复用本局临时官方推荐缓存：%d 条角色记录（免重复点击查询）", loaded_keys)

    def put(
        self,
        keys: List[str],
        primary_feats: List[Tuple[np.ndarray, np.ndarray]],
        secondary_feats: List[Tuple[np.ndarray, np.ndarray]],
    ) -> None:
        clean_keys = [k.strip() for k in keys if k and k.strip()]
        if not clean_keys:
            return
        for k in clean_keys:
            self._store[k] = (primary_feats, secondary_feats)
        if self.cache_dir is None:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            idx_path = self.cache_dir / "index.json"
            meta: Dict[str, Dict[str, List[str]]] = {}
            if idx_path.exists():
                try:
                    meta = json.loads(idx_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            stem = self._stem(clean_keys[0])
            p_files: List[str] = []
            s_files: List[str] = []
            for idx, (img, _hist) in enumerate(primary_feats):
                fn = f"{stem}_p_{idx}.png"
                cv2.imwrite(str(self.cache_dir / fn), img)
                p_files.append(fn)
            for idx, (img, _hist) in enumerate(secondary_feats):
                fn = f"{stem}_s_{idx}.png"
                cv2.imwrite(str(self.cache_dir / fn), img)
                s_files.append(fn)
            for k in clean_keys:
                meta[k] = {"primary": p_files, "secondary": s_files}
            idx_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.debug("写入本局官方推荐临时缓存失败: %s", exc)

    def clear(self) -> None:
        self._store.clear()
        if self.cache_dir is not None and self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)
            parent = self.cache_dir.parent
            if parent.name == "run_cache" and parent.exists():
                try:
                    if not any(parent.iterdir()):
                        parent.rmdir()
                except Exception:
                    pass


class PortraitBank:
    """
    Self-learning portrait matcher for board/bench hero cards.
    Learns exact 1:1 bench portraits whenever the bot buys a named unit from the shop,
    persists them under data/portraits/, and identifies board/bench units across nodes & runs.
    """

    def __init__(self, store_dir: Optional[Path] = None) -> None:
        self.store_dir = store_dir
        self._templates: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
        self._index_map: Dict[str, str] = {}
        if self.store_dir is not None:
            self._load_disk_cache()

    @staticmethod
    def _hs_hist(bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        return hist

    @staticmethod
    def _safe_id(name: str) -> str:
        return hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]

    def _load_disk_cache(self) -> None:
        if self.store_dir is None:
            return
        idx_path = self.store_dir / "index.json"
        if not idx_path.exists():
            return
        try:
            self._index_map = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("读取头像缓存索引失败: %s", exc)
            return
        loaded = 0
        for file_stem, unit_name in self._index_map.items():
            img_path = self.store_dir / f"{file_stem}.png"
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                continue
            if img.shape[:2] != (64, 64):
                img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
            self._templates.setdefault(unit_name, []).append((img, self._hs_hist(img)))
            loaded += 1
        if loaded:
            logger.info("已加载本地角色头像库：%d 个模板（%d 位角色）", loaded, len(self._templates))

    def learn(self, unit_name: str, patch_bgr: Optional[np.ndarray]) -> None:
        """Record a 64x64 portrait template for canonical unit_name (rejects washed-out white buy-flash frames)."""
        if not unit_name or patch_bgr is None or patch_bgr.size == 0:
            return
        if patch_bgr.shape[:2] != (64, 64):
            patch_bgr = cv2.resize(patch_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        # Reject only truly washed-out pure-white blank frames (real silver/white-haired units like 银狼/阿哈/真珠 have mean ~226..243, std ~33..50!)
        if float(patch_bgr.mean()) > 250.0 or float(patch_bgr.std()) < 12.0:
            logger.debug("跳过纯白过曝帧，暂不录入头像模板 (%s)", unit_name)
            return
        hist = self._hs_hist(patch_bgr)
        existing = self._templates.setdefault(unit_name, [])
        # Avoid storing near-identical duplicate templates for the same unit
        for prev_img, prev_hist in existing:
            if self._similarity(patch_bgr, hist, prev_img, prev_hist) >= 0.94:
                return
        if len(existing) >= 3:
            existing.pop(0)
        existing.append((patch_bgr.copy(), hist))
        if self.store_dir is not None:
            try:
                self.store_dir.mkdir(parents=True, exist_ok=True)
                stem = f"{self._safe_id(unit_name)}_{len(existing)}"
                cv2.imwrite(str(self.store_dir / f"{stem}.png"), patch_bgr)
                self._index_map[stem] = unit_name
                (self.store_dir / "index.json").write_text(
                    json.dumps(self._index_map, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.debug("保存头像模板失败 (%s): %s", unit_name, exc)

    @staticmethod
    def _similarity(
        patch_a: np.ndarray,
        hist_a: np.ndarray,
        patch_b: np.ndarray,
        hist_b: np.ndarray,
    ) -> float:
        # Shift-invariant matching: search inner 48x48 template across 64x64 patch (±8px alignment tolerance!)
        tmpl_inner = patch_b[8:56, 8:56]
        res = cv2.matchTemplate(patch_a, tmpl_inner, cv2.TM_CCOEFF_NORMED)
        ncc = float(res.max()) if res.size else 0.0
        hist_corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
        return 0.65 * ncc + 0.35 * hist_corr

    def match(
        self,
        patch_bgr: Optional[np.ndarray],
        min_score: float = 0.72,
    ) -> Optional[Tuple[str, float]]:
        """Match a 64x64 board/bench portrait patch against all learned unit templates."""
        if patch_bgr is None or patch_bgr.size == 0 or not self._templates:
            return None
        if patch_bgr.shape[:2] != (64, 64):
            patch_bgr = cv2.resize(patch_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        hist = self._hs_hist(patch_bgr)

        scores: List[Tuple[float, str]] = []
        for unit_name, tmpl_list in self._templates.items():
            best_for_unit = max(self._similarity(patch_bgr, hist, t_img, t_hist) for t_img, t_hist in tmpl_list)
            scores.append((best_for_unit, unit_name))
        if not scores:
            return None
        scores.sort(key=lambda pair: pair[0], reverse=True)
        best_score, best_name = scores[0]
        if best_score < min_score:
            return None
        margin_req = 0.015 if best_score >= 0.75 else 0.04
        if len(scores) >= 2 and best_score < 0.84 and (best_score - scores[1][0]) < margin_req:
            return None
        return best_name, best_score
