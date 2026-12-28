from __future__ import annotations

import logging
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from cw_auto.config_loader import ConfigBundle
from cw_auto.ocr_engine import OcrEngine
from cw_auto.vision import VisionAnalyzer
from cw_auto.win32_client import Win32GameClient

logger = logging.getLogger(__name__)


def run_one_shot_inspect(
    bundle: ConfigBundle,
    team_id: Optional[str] = None,
    image_path: Optional[Path] = None,
) -> Tuple[Path, str]:
    """Capture 1600x900 client frame (or load an image), run OCR + Vision, and save annotated PNG."""
    team = bundle.get_team(team_id)
    ocr = OcrEngine()
    vision = VisionAnalyzer(ocr, bundle.layout, team, bundle.recipes)

    if image_path is not None:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        size_label = f"{frame.shape[1]}x{frame.shape[0]} (from file)"
    else:
        client = Win32GameClient(bundle.settings.window, dry_run=True)
        frame, rect = client.capture_frame()
        size_label = f"{rect.width}x{rect.height} (hwnd={rect.hwnd})"

    snap = vision.analyze(frame)
    ts = time.strftime("%Y%m%d_%H%M%S")
    raw_out = bundle.root / "captures" / f"raw_{ts}.png"
    debug_out = bundle.root / "captures" / f"inspect_{ts}.png"
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(raw_out), frame)
    vision.render_debug_overlay(frame, snap, save_path=debug_out)

    lines = [
        f"画面尺寸: {size_label}",
        f"识别状态: {snap.state.value}",
        f"位面节点: {snap.stage_text or '未识别'} | 生命: {snap.hp} | 金币: {snap.gold} | 等级: {snap.level} | 人口: {snap.pop_current}/{snap.pop_max}",
        f"识别到的按钮: {list(snap.action_buttons.keys())}",
        f"OCR 词条数: {len(snap.raw_texts)}",
    ]
    if snap.shop_slots:
        shop_desc = [
            f"[{s.index}] {s.matched_unit or s.raw_text or '空'}(高亮={s.is_highlighted}, 费={s.cost})"
            for s in snap.shop_slots
        ]
        lines.append("商店槽位: " + " | ".join(shop_desc))
    if snap.choice_cards:
        cards_desc = [
            f"[{c.index}] {c.title or '空'}(未收录={c.is_uncollected})"
            for c in snap.choice_cards
        ]
        lines.append("三选一卡片: " + " | ".join(cards_desc))
    lines.append(f"原图已保存: {raw_out}")
    lines.append(f"标注图已保存: {debug_out}")
    return debug_out, "\n".join(lines)


class LayoutCalibratorApp:
    """Interactive Tkinter ROI calibrator for 1600x900 windowed screenshots."""

    DISPLAY_MAX_W = 1120
    DISPLAY_MAX_H = 630

    def __init__(self, bundle: ConfigBundle, image_path: Optional[Path] = None) -> None:
        self.bundle = bundle
        self.layout = bundle.layout.model_copy(deep=True)
        self.frame_bgr: Optional[np.ndarray] = None
        self.scale: float = 1.0
        self.tk_img: Optional[ImageTk.PhotoImage] = None
        self._drag_start: Optional[Tuple[int, int]] = None
        self._drag_rect_id: Optional[int] = None

        self.root = tk.Tk()
        self.root.title("货币战争 1600×900 坐标与 ROI 可视化校准器")
        self.root.geometry("1420x740")
        self.root.configure(bg="#181a20")

        self._build_ui()
        if image_path is not None:
            self._load_image_file(image_path)
        else:
            self._capture_live_window(silent_fail=True)

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="截取游戏窗口 (1600×900)", command=self._capture_live_window).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="加载本地截图...", command=self._choose_image_file).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="运行 OCR 诊断测试", command=self._run_ocr_test).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="保存到 layout_1600x900.yaml", command=self._save_layout).pack(side=tk.RIGHT, padx=4)

        self.status_var = tk.StringVar(value="提示：先截取星穹铁道 1600×900 窗口，再在左侧选择 ROI 并在画面上拖拽框选即可校准。")
        ttk.Label(top, textvariable=self.status_var).pack(side=tk.LEFT, padx=12)

        body = ttk.Frame(self.root, padding=6)
        body.pack(fill=tk.BOTH, expand=True)

        # Left panel: ROI selector
        left = ttk.Frame(body, width=250)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))

        ttk.Label(left, text="选择要校准的区域 (ROI):").pack(anchor=tk.W)
        self.roi_list = tk.Listbox(left, width=28, height=24, bg="#22252e", fg="#e6e6e6", selectbackground="#3b82f6")
        self.roi_list.pack(fill=tk.Y, expand=True, pady=4)
        for key in self.layout.rois.keys():
            self.roi_list.insert(tk.END, f"roi:{key}")
        for idx in range(len(self.layout.shop_slots)):
            self.roi_list.insert(tk.END, f"shop_slot:{idx}")
        for idx in range(len(self.layout.choice_slots)):
            self.roi_list.insert(tk.END, f"choice_slot:{idx}")
        self.roi_list.selection_set(0)
        self.roi_list.bind("<<ListboxSelect>>", lambda _e: self._redraw())

        # Right panel: image canvas
        self.canvas = tk.Canvas(
            body,
            width=self.DISPLAY_MAX_W,
            height=self.DISPLAY_MAX_H,
            bg="#101216",
            highlightthickness=1,
            highlightbackground="#333844",
        )
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

    def _selected_target(self) -> Optional[Tuple[str, str]]:
        sel = self.roi_list.curselection()
        if not sel:
            return None
        raw = self.roi_list.get(sel[0])
        kind, key = raw.split(":", 1)
        return kind, key

    def _capture_live_window(self, silent_fail: bool = False) -> None:
        try:
            client = Win32GameClient(self.bundle.settings.window, dry_run=True)
            frame, rect = client.capture_frame()
            self.frame_bgr = frame
            self.status_var.set(f"已截取游戏客户区 {rect.width}×{rect.height}（在画布上拖拽鼠标即可更新选中框）")
            self._redraw()
        except Exception as exc:
            if not silent_fail:
                messagebox.showwarning("截图失败", str(exc))
            else:
                self.status_var.set(f"未检测到游戏窗口，可点击「截取游戏窗口」或「加载本地截图」。({exc})")

    def _choose_image_file(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 1600×900 截图",
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")],
        )
        if path:
            self._load_image_file(Path(path))

    def _load_image_file(self, path: Path) -> None:
        frame = cv2.imread(str(path))
        if frame is None:
            messagebox.showerror("加载失败", f"无法打开图片: {path}")
            return
        self.frame_bgr = frame
        self.status_var.set(f"已加载截图 {path.name} ({frame.shape[1]}×{frame.shape[0]})")
        self._redraw()

    def _redraw(self) -> None:
        self.canvas.delete("all")
        if self.frame_bgr is None:
            return
        h, w = self.frame_bgr.shape[:2]
        self.scale = min(self.DISPLAY_MAX_W / w, self.DISPLAY_MAX_H / h)
        dw, dh = int(w * self.scale), int(h * self.scale)

        rgb = cv2.cvtColor(self.frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((dw, dh), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(pil)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)

        target = self._selected_target()
        for name, roi in self.layout.rois.items():
            is_sel = target == ("roi", name)
            self._draw_norm_box(roi, dw, dh, name, "#ffcc00" if is_sel else "#22d3ee", 3 if is_sel else 1)
        for idx, roi in enumerate(self.layout.shop_slots):
            is_sel = target == ("shop_slot", str(idx))
            self._draw_norm_box(roi, dw, dh, f"shop[{idx}]", "#ffcc00" if is_sel else "#4ade80", 3 if is_sel else 1)
        for idx, roi in enumerate(self.layout.choice_slots):
            is_sel = target == ("choice_slot", str(idx))
            self._draw_norm_box(roi, dw, dh, f"choice[{idx}]", "#ffcc00" if is_sel else "#f472b6", 3 if is_sel else 1)

    def _draw_norm_box(self, roi: list[float], dw: int, dh: int, label: str, color: str, width: int) -> None:
        x1, y1, x2, y2 = roi[0] * dw, roi[1] * dh, roi[2] * dw, roi[3] * dh
        self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=width)
        self.canvas.create_text(x1 + 4, y1 + 10, anchor=tk.W, text=label, fill=color, font=("Consolas", 9, "bold"))

    def _on_mouse_down(self, event: tk.Event) -> None:
        if self.frame_bgr is None:
            return
        self._drag_start = (event.x, event.y)
        if self._drag_rect_id is not None:
            self.canvas.delete(self._drag_rect_id)
        self._drag_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#ff4444", width=2, dash=(4, 2)
        )

    def _on_mouse_drag(self, event: tk.Event) -> None:
        if self._drag_start is None or self._drag_rect_id is None:
            return
        self.canvas.coords(self._drag_rect_id, self._drag_start[0], self._drag_start[1], event.x, event.y)

    def _on_mouse_up(self, event: tk.Event) -> None:
        if self.frame_bgr is None or self._drag_start is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None
        if abs(x1 - x0) < 8 or abs(y1 - y0) < 8:
            return

        h, w = self.frame_bgr.shape[:2]
        dw, dh = w * self.scale, h * self.scale
        nx1 = round(max(0.0, min(1.0, min(x0, x1) / dw)), 4)
        ny1 = round(max(0.0, min(1.0, min(y0, y1) / dh)), 4)
        nx2 = round(max(0.0, min(1.0, max(x0, x1) / dw)), 4)
        ny2 = round(max(0.0, min(1.0, max(y0, y1) / dh)), 4)

        target = self._selected_target()
        if not target:
            return
        kind, key = target
        new_box = [nx1, ny1, nx2, ny2]
        if kind == "roi":
            self.layout.rois[key] = new_box
        elif kind == "shop_slot":
            self.layout.shop_slots[int(key)] = new_box
        elif kind == "choice_slot":
            self.layout.choice_slots[int(key)] = new_box

        self.status_var.set(f"已更新 {kind}:{key} -> {new_box}（别忘了点击右上角保存）")
        self._redraw()

    def _run_ocr_test(self) -> None:
        if self.frame_bgr is None:
            messagebox.showinfo("提示", "请先截取游戏窗口或加载一张截图。")
            return
        team = self.bundle.get_team()
        vision = VisionAnalyzer(OcrEngine(), self.layout, team, self.bundle.recipes)
        snap = vision.analyze(self.frame_bgr)
        out = self.bundle.root / "captures" / "calibrator_ocr_preview.png"
        vision.render_debug_overlay(self.frame_bgr, snap, save_path=out)
        messagebox.showinfo(
            "OCR 诊断结果",
            f"状态: {snap.state.value}\n"
            f"节点: {snap.stage_text or '-'} | HP: {snap.hp} | 金币: {snap.gold} | 等级: {snap.level}\n"
            f"按钮: {list(snap.action_buttons.keys())}\n"
            f"OCR 词条数: {len(snap.raw_texts)}\n"
            f"标注预览图已保存至:\n{out}",
        )

    def _save_layout(self) -> None:
        path = self.bundle.save_layout(self.layout)
        messagebox.showinfo("保存成功", f"已将校准后的 1600×900 布局保存至:\n{path}")

    def run(self) -> None:
        self.root.mainloop()
