from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import random
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from cw_auto.models import SafetyConfig, WindowConfig

logger = logging.getLogger(__name__)


def is_admin() -> bool:
    """Return True if current Python process has Windows Administrator privileges."""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def relaunch_as_admin() -> bool:
    """Relaunch the current script with UAC Administrator prompt (required to click elevated StarRail.exe)."""
    try:
        params = " ".join(f'"{a}"' for a in sys.argv)
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", sys.executable, params, None, 1)
        return int(rc) > 32
    except Exception as exc:
        logger.error("请求管理员权限失败: %s", exc)
        return False

# Virtual key map for common hotkeys and game keys
VK_MAP = {
    "F1": 0x70,
    "F2": 0x71,
    "F3": 0x72,
    "F4": 0x73,
    "F5": 0x74,
    "F6": 0x75,
    "F7": 0x76,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
    "F11": 0x7A,
    "F12": 0x7B,
    "ESC": 0x1B,
    "SPACE": 0x20,
    "ENTER": 0x0D,
    "V": 0x56,
    "D": 0x44,
    "F": 0x46,
}


def enable_dpi_awareness() -> None:
    """Ensure Per-Monitor DPI awareness so 1600x900 client coordinates stay exact under Windows scaling."""
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


@dataclass
class ClientRect:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(1, self.height)


class GlobalSafetyMonitor:
    """Background Win32 key polling for emergency stop (F8) and pause toggle (F9)."""

    def __init__(
        self,
        safety_cfg: SafetyConfig,
        on_stop: Optional[Callable[[], None]] = None,
        on_pause_toggle: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self.cfg = safety_cfg
        self.on_stop = on_stop
        self.on_pause_toggle = on_pause_toggle
        self.stop_event = threading.Event()
        self.paused = False
        self._monitor_exit = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_bot_cursor: Optional[Tuple[int, int]] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._monitor_exit.clear()
        self.stop_event.clear()
        self.paused = False
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="SafetyMonitor")
        self._thread.start()

    def shutdown(self) -> None:
        self._monitor_exit.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def note_bot_cursor(self, x: int, y: int) -> None:
        self._last_bot_cursor = (x, y)

    def check_user_mouse_hijack(self) -> bool:
        if not self.cfg.pause_on_user_mouse_move or self._last_bot_cursor is None:
            return False
        pt = ctypes.wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            dx = abs(pt.x - self._last_bot_cursor[0])
            dy = abs(pt.y - self._last_bot_cursor[1])
            if max(dx, dy) >= self.cfg.user_mouse_move_threshold_px:
                self.paused = True
                logger.warning(
                    "检测到鼠标被手动移动 (%d, %d)，已自动暂停。按 %s 恢复。",
                    dx,
                    dy,
                    self.cfg.pause_toggle_hotkey,
                )
                if self.on_pause_toggle:
                    self.on_pause_toggle(True)
                self._last_bot_cursor = None
                return True
        return False

    def _poll_loop(self) -> None:
        user32 = ctypes.windll.user32
        vk_stop = VK_MAP.get(self.cfg.emergency_stop_hotkey.upper(), 0x77)
        vk_pause = VK_MAP.get(self.cfg.pause_toggle_hotkey.upper(), 0x78)
        prev_pause_down = False
        while not self._monitor_exit.is_set():
            if user32.GetAsyncKeyState(vk_stop) & 0x8000:
                if not self.stop_event.is_set():
                    logger.warning("触发紧急停止热键 (%s)!", self.cfg.emergency_stop_hotkey)
                    self.stop_event.set()
                    if self.on_stop:
                        self.on_stop()
            pause_down = bool(user32.GetAsyncKeyState(vk_pause) & 0x8000)
            if pause_down and not prev_pause_down:
                self.paused = not self.paused
                self._last_bot_cursor = None
                logger.info("热键切换暂停状态 -> %s", "已暂停" if self.paused else "已恢复")
                if self.on_pause_toggle:
                    self.on_pause_toggle(self.paused)
            prev_pause_down = pause_down
            time.sleep(0.06)


class Win32GameClient:
    """Handles window discovery, 1600x900 client capture, and SendInput mouse/keyboard actions."""

    def __init__(
        self,
        window_cfg: WindowConfig,
        dry_run: bool = False,
        delay_range: Tuple[float, float] = (0.18, 0.35),
        safety: Optional[GlobalSafetyMonitor] = None,
    ) -> None:
        enable_dpi_awareness()
        self.window_cfg = window_cfg
        self.dry_run = dry_run
        self.delay_range = delay_range
        self.safety = safety
        self._rect: Optional[ClientRect] = None

    def find_window(self) -> Optional[ClientRect]:
        import os
        import win32gui
        import win32process

        my_pid = os.getpid()
        found: List[Tuple[int, str]] = []

        def _enum_cb(hwnd: int, _extra: object) -> None:
            if not win32gui.IsWindowVisible(hwnd):
                return
            try:
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid == my_pid:
                    return
            except Exception:
                pass
            title = win32gui.GetWindowText(hwnd)
            if not title:
                return
            for kw in self.window_cfg.title_keywords:
                if kw.lower() in title.lower():
                    found.append((hwnd, title))
                    return

        win32gui.EnumWindows(_enum_cb, None)
        if not found:
            self._rect = None
            return None

        # Prefer non-minimized window with largest client area
        best: Optional[ClientRect] = None
        for hwnd, title in found:
            if win32gui.IsIconic(hwnd):
                continue
            l, t, r, b = win32gui.GetClientRect(hwnd)
            w, h = r - l, b - t
            if w < 320 or h < 180:
                continue
            sx, sy = win32gui.ClientToScreen(hwnd, (0, 0))
            cand = ClientRect(hwnd=hwnd, title=title, left=sx, top=sy, width=w, height=h)
            if best is None or (cand.width * cand.height > best.width * best.height):
                best = cand

        self._rect = best
        if best is not None:
            if best.width != self.window_cfg.expected_width or best.height != self.window_cfg.expected_height:
                logger.info(
                    "检测到窗口客户区 %dx%d（配置参考 %dx%d，将自动按归一化比例映射）",
                    best.width,
                    best.height,
                    self.window_cfg.expected_width,
                    self.window_cfg.expected_height,
                )
        return best

    def get_client_rect(self, refresh: bool = True) -> ClientRect:
        if refresh or self._rect is None:
            rect = self.find_window()
            if rect is None:
                raise RuntimeError(
                    f"未找到运行中的游戏窗口（匹配标题: {self.window_cfg.title_keywords}）。"
                    "请确保《崩坏：星穹铁道》已打开且未最小化。"
                )
            return rect
        return self._rect

    def is_target_elevated_blocked(self) -> bool:
        """Return True if target game process requires admin elevation that our process lacks (UIPI block)."""
        if is_admin():
            return False
        rect = self.find_window()
        if rect is None:
            return False
        try:
            import win32process

            _, pid = win32process.GetWindowThreadProcessId(rect.hwnd)
            handle = ctypes.windll.kernel32.OpenProcess(0x0400, False, pid)
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return False
            # ERROR_ACCESS_DENIED (5) means the game runs elevated while we do not
            return ctypes.GetLastError() == 5
        except Exception:
            return False

    def focus_window(self) -> None:
        if self.dry_run:
            return
        import win32gui

        rect = self.get_client_rect(refresh=True)
        if win32gui.GetForegroundWindow() != rect.hwnd:
            try:
                win32gui.SetForegroundWindow(rect.hwnd)
                time.sleep(0.15)
            except Exception as exc:
                logger.debug("SetForegroundWindow 提示: %s", exc)

    def capture_frame(self) -> Tuple[np.ndarray, ClientRect]:
        """
        Capture ONLY the game client area as BGR numpy array.
        Uses Win32 PrintWindow(PW_RENDERFULLCONTENT) first so overlapping windows (like our GUI)
        never pollute OCR; falls back to mss screen capture if PrintWindow yields an empty/black frame.
        """
        rect = self.get_client_rect(refresh=True)
        bgr = self._capture_via_print_window(rect)
        if bgr is not None:
            return bgr, rect

        import mss

        monitor = {
            "left": rect.left,
            "top": rect.top,
            "width": rect.width,
            "height": rect.height,
        }
        with mss.mss() as sct:
            raw = sct.grab(monitor)
            img = np.asarray(raw)  # BGRA
            bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return bgr, rect

    @staticmethod
    def _capture_via_print_window(rect: ClientRect) -> Optional[np.ndarray]:
        """Capture window bitmap directly via Win32 PrintWindow (immune to overlapping windows)."""
        try:
            import win32gui
            import win32ui

            hwnd_dc = win32gui.GetWindowDC(rect.hwnd)
            if not hwnd_dc:
                return None
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()

            win_l, win_t, win_r, win_b = win32gui.GetWindowRect(rect.hwnd)
            win_w, win_h = win_r - win_l, win_b - win_t
            if win_w <= 0 or win_h <= 0:
                save_dc.DeleteDC()
                mfc_dc.DeleteDC()
                win32gui.ReleaseDC(rect.hwnd, hwnd_dc)
                return None

            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, win_w, win_h)
            save_dc.SelectObject(bmp)

            # PW_RENDERFULLCONTENT = 2 (works with DirectX/DWM windows on Win10/11)
            ok = ctypes.windll.user32.PrintWindow(rect.hwnd, save_dc.GetSafeHdc(), 2)
            raw_bytes = bmp.GetBitmapBits(True)
            img = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((win_h, win_w, 4))

            win32gui.DeleteObject(bmp.GetHandle())
            save_dc.DeleteDC()
            mfc_dc.DeleteDC()
            win32gui.ReleaseDC(rect.hwnd, hwnd_dc)

            if not ok:
                return None

            # Crop exact client area from full window bitmap
            off_x = max(0, rect.left - win_l)
            off_y = max(0, rect.top - win_t)
            client_bgra = img[off_y : off_y + rect.height, off_x : off_x + rect.width]
            if client_bgra.shape[0] != rect.height or client_bgra.shape[1] != rect.width:
                return None

            bgr = cv2.cvtColor(client_bgra, cv2.COLOR_BGRA2BGR)
            # Validate frame is not blank/black (some fullscreen-exclusive DirectX modes return black)
            if float(np.mean(bgr)) < 3.0:
                return None
            return bgr
        except Exception as exc:
            logger.debug("PrintWindow 回退到 mss: %s", exc)
            return None

    def _sleep_human(self) -> None:
        lo, hi = self.delay_range
        time.sleep(random.uniform(lo, hi))

    def _to_screen(self, cx: int, cy: int) -> Tuple[int, int]:
        rect = self.get_client_rect(refresh=True)
        return rect.left + cx, rect.top + cy

    def _move_cursor_screen(self, sx: int, sy: int) -> None:
        ctypes.windll.user32.SetCursorPos(int(sx), int(sy))
        if self.safety:
            self.safety.note_bot_cursor(int(sx), int(sy))

    def click(self, cx: int, cy: int, label: str = "") -> None:
        """Click client-relative coordinate (cx, cy)."""
        if self.safety and (self.safety.stop_event.is_set() or self.safety.paused):
            return
        if self.safety and self.safety.check_user_mouse_hijack():
            return
        sx, sy = self._to_screen(cx, cy)
        if self.dry_run:
            logger.info("[DRY-RUN] CLICK (%d, %d) %s", cx, cy, label)
            return

        self.focus_window()
        jitter_x = sx + random.randint(-2, 2)
        jitter_y = sy + random.randint(-2, 2)
        self._move_cursor_screen(jitter_x, jitter_y)
        time.sleep(0.05)
        user32 = ctypes.windll.user32
        user32.mouse_event(0x0002, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTDOWN
        time.sleep(random.uniform(0.04, 0.08))
        user32.mouse_event(0x0004, 0, 0, 0, 0)  # MOUSEEVENTF_LEFTUP
        logger.debug("CLICK client=(%d,%d) screen=(%d,%d) %s", cx, cy, jitter_x, jitter_y, label)
        self._sleep_human()

    def drag(
        self,
        src: Tuple[int, int],
        dst: Tuple[int, int],
        duration: float = 0.28,
        steps: int = 12,
        label: str = "",
    ) -> None:
        """Smoothly drag from client-relative src to dst (for placing units / equipping items)."""
        if self.safety and (self.safety.stop_event.is_set() or self.safety.paused):
            return
        if self.safety and self.safety.check_user_mouse_hijack():
            return
        sx1, sy1 = self._to_screen(*src)
        sx2, sy2 = self._to_screen(*dst)
        if self.dry_run:
            logger.info("[DRY-RUN] DRAG %s -> %s %s", src, dst, label)
            return

        self.focus_window()
        user32 = ctypes.windll.user32
        self._move_cursor_screen(sx1, sy1)
        time.sleep(0.06)
        user32.mouse_event(0x0002, 0, 0, 0, 0)
        time.sleep(0.06)
        step_sleep = max(0.01, duration / max(1, steps))
        for i in range(1, steps + 1):
            t = i / steps
            nx = int(round(sx1 + (sx2 - sx1) * t))
            ny = int(round(sy1 + (sy2 - sy1) * t))
            self._move_cursor_screen(nx, ny)
            time.sleep(step_sleep)
        time.sleep(0.05)
        user32.mouse_event(0x0004, 0, 0, 0, 0)
        logger.debug("DRAG %s -> %s %s", src, dst, label)
        self._sleep_human()

    def press_key(self, key_name: str, label: str = "") -> None:
        """Send a single virtual key tap (e.g., 'V' for auto-battle)."""
        if self.safety and (self.safety.stop_event.is_set() or self.safety.paused):
            return
        vk = VK_MAP.get(key_name.upper())
        if vk is None:
            raise ValueError(f"Unsupported key: {key_name}")
        if self.dry_run:
            logger.info("[DRY-RUN] KEY '%s' %s", key_name, label)
            return

        self.focus_window()
        user32 = ctypes.windll.user32
        user32.keybd_event(vk, 0, 0, 0)
        time.sleep(random.uniform(0.04, 0.08))
        user32.keybd_event(vk, 0, 0x0002, 0)  # KEYEVENTF_KEYUP
        logger.debug("KEY '%s' %s", key_name, label)
        self._sleep_human()
