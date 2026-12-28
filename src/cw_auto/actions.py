from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

from cw_auto.models import GameSnapshot, LayoutConfig
from cw_auto.win32_client import Win32GameClient

logger = logging.getLogger(__name__)


class GameActionController:
    """High-level semantic actions over Win32GameClient + normalized LayoutConfig."""

    def __init__(self, client: Win32GameClient, layout: LayoutConfig) -> None:
        self.client = client
        self.layout = layout

    def _fallback_px(self, key: str, w: int, h: int) -> Tuple[int, int]:
        pt = self.layout.fallback_points[key]
        return self.layout.point_to_px(pt, w, h)

    def click_button(
        self,
        snap: GameSnapshot,
        ocr_key: str,
        fallback_key: Optional[str] = None,
        label: str = "",
    ) -> bool:
        if ocr_key in snap.action_buttons:
            cx, cy = snap.action_buttons[ocr_key]
            self.client.click(cx, cy, label=label or f"OCR:{ocr_key}")
            return True
        if fallback_key and fallback_key in self.layout.fallback_points:
            cx, cy = self._fallback_px(fallback_key, snap.frame_width, snap.frame_height)
            self.client.click(cx, cy, label=label or f"FALLBACK:{fallback_key}")
            return True
        logger.debug("未找到可点击按钮 ocr=%s fallback=%s", ocr_key, fallback_key)
        return False

    def buy_shop_slot(self, snap: GameSnapshot, slot_idx: int) -> None:
        if 0 <= slot_idx < len(snap.shop_slots):
            cx, cy = snap.shop_slots[slot_idx].center_px
            unit_name = snap.shop_slots[slot_idx].matched_unit or snap.shop_slots[slot_idx].raw_text
            self.client.click(cx, cy, label=f"购买商店槽位[{slot_idx}] {unit_name}")

    def open_shop(self, snap: GameSnapshot) -> None:
        self.click_button(snap, "open_shop", "open_shop_btn", label="展开商店")
        # Wait for shop drawer slide-down animation to settle cleanly
        time.sleep(0.45)

    def close_shop(self, snap: GameSnapshot) -> None:
        if "close_shop" in snap.action_buttons:
            self.click_button(snap, "close_shop", label="收起商店")
        else:
            self.click_button(snap, "open_shop", "open_shop_btn", label="点击商店按钮收起")
        time.sleep(0.38)

    def refresh_shop(self, snap: GameSnapshot) -> None:
        self.click_button(snap, "refresh_shop", "refresh_shop_btn", label="刷新商店")

    def buy_exp(self, snap: GameSnapshot) -> None:
        self.click_button(snap, "buy_exp", "buy_exp_btn", label="购买经验升级")

    def start_battle(self, snap: GameSnapshot) -> None:
        self.click_button(snap, "start_battle", "start_battle_btn", label="进入战斗")

    def select_choice_card(self, snap: GameSnapshot, card_idx: int, reason: str = "") -> None:
        if 0 <= card_idx < len(snap.choice_cards):
            cx, cy = snap.choice_cards[card_idx].center_px
        else:
            roi = self.layout.choice_slots[min(card_idx, len(self.layout.choice_slots) - 1)]
            x1, y1, x2, y2 = self.layout.roi_to_px(roi, snap.frame_width, snap.frame_height)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        self.client.click(cx, cy, label=f"选择卡片[{card_idx}] {reason}")
        # Wait for card highlight animation, then click confirm if present, then let modal dismiss settle
        if "confirm" in snap.action_buttons:
            time.sleep(0.35)
            self.click_button(snap, "confirm", "confirm_choice_btn", label="确认卡片选择")
        time.sleep(0.30)

    def synthesize_equipment(self, snap: GameSnapshot, slot_a: int, slot_b: int, target_name: str) -> None:
        slots = self.layout.equipment_slots
        if slot_a >= len(slots) or slot_b >= len(slots):
            return
        src = self.layout.point_to_px(slots[slot_a], snap.frame_width, snap.frame_height)
        dst = self.layout.point_to_px(slots[slot_b], snap.frame_width, snap.frame_height)
        self.client.drag(src, dst, label=f"合成装备 {target_name} ({slot_a}->{slot_b})")
        # In-bag synthesis opens an inline '[A]+[B]=[Res] [×] [✓]' bar right below slot_b;
        # click the green ✓ directly below slot_b (calibrated on 1600x900: dx=-0.009*w, dy=+0.073*h).
        time.sleep(0.28)
        confirm_x = max(0, min(snap.frame_width - 1, dst[0] - int(round(0.009 * snap.frame_width))))
        confirm_y = max(0, min(snap.frame_height - 1, dst[1] + int(round(0.073 * snap.frame_height))))
        self.client.click(confirm_x, confirm_y, label=f"点击绿色对勾确认合成「{target_name}」")

    def drag_equipment_to_unit(
        self,
        snap: GameSnapshot,
        equip_idx: int,
        board_idx: int,
        frontline: bool = True,
    ) -> None:
        if equip_idx >= len(self.layout.equipment_slots):
            return
        src = self.layout.point_to_px(self.layout.equipment_slots[equip_idx], snap.frame_width, snap.frame_height)
        target_slots = (
            self.layout.frontline_slots
            if frontline
            else (snap.active_backline_coords or self.layout.backline_slots)
        )
        dst = self.layout.point_to_px(
            target_slots[min(board_idx, len(target_slots) - 1)], snap.frame_width, snap.frame_height
        )
        self.client.drag(src, dst, label=f"穿戴装备[{equip_idx}] -> {'前排' if frontline else '后台'}[{board_idx}]")
        time.sleep(0.25)

    def wrench_unit(self, snap: GameSnapshot, board_idx: int, frontline: bool = True) -> None:
        """Drag the free infinite wrench (拆装扳手) onto a board unit to unequip all its items back to the bag."""
        wrench_pt = self.layout.fallback_points.get("wrench_btn", [0.960, 0.150])
        target_slots = (
            self.layout.frontline_slots
            if frontline
            else (snap.active_backline_coords or self.layout.backline_slots)
        )
        src = self.layout.point_to_px(wrench_pt, snap.frame_width, snap.frame_height)
        dst = self.layout.point_to_px(
            target_slots[min(board_idx, len(target_slots) - 1)], snap.frame_width, snap.frame_height
        )
        self.client.drag(
            src,
            dst,
            duration=0.40,
            steps=16,
            label=f"免费拆装扳手 -> {'前排' if frontline else '后台'}[{board_idx}]",
        )

    def drag_consumable_to_unit(
        self,
        snap: GameSnapshot,
        consumable_idx: int,
        board_idx: int,
        frontline: bool = True,
        item_label: str = "复制器",
    ) -> None:
        """Drag a verified Plane-3 consumable (e.g. 复制器/投影仪) from top-right slot onto a target hero."""
        xs = (0.920, 0.880, 0.840)
        cx = xs[min(max(0, consumable_idx), len(xs) - 1)]
        src = self.layout.point_to_px([cx, 0.150], snap.frame_width, snap.frame_height)
        target_slots = (
            self.layout.frontline_slots
            if frontline
            else (snap.active_backline_coords or self.layout.backline_slots)
        )
        dst = self.layout.point_to_px(
            target_slots[min(board_idx, len(target_slots) - 1)], snap.frame_width, snap.frame_height
        )
        self.client.drag(
            src,
            dst,
            duration=0.42,
            steps=16,
            label=f"消耗品「{item_label}」[{consumable_idx}] -> {'前排' if frontline else '后台'}[{board_idx}]",
        )

    def sell_bench_unit(self, snap: GameSnapshot, bench_idx: int, use_alt_corner: bool = False) -> None:
        bench_pt = self.layout.bench_slots[min(bench_idx, len(self.layout.bench_slots) - 1)]
        key = "sell_drop_zone_alt" if use_alt_corner else "sell_drop_zone"
        sell_pt = self.layout.fallback_points.get(key, [0.94, 0.88])
        src = self.layout.point_to_px(bench_pt, snap.frame_width, snap.frame_height)
        dst = self.layout.point_to_px(sell_pt, snap.frame_width, snap.frame_height)
        self.client.drag(src, dst, duration=0.45, steps=18, label=f"拖拽出售备战席杂牌[{bench_idx}] -> 底角")

    def drag_bench_to_board(
        self,
        snap: GameSnapshot,
        bench_idx: int,
        board_idx: int,
        frontline: bool = True,
    ) -> None:
        bench_pt = self.layout.bench_slots[min(bench_idx, len(self.layout.bench_slots) - 1)]
        target_slots = (
            self.layout.frontline_slots
            if frontline
            else (snap.active_backline_coords or self.layout.backline_slots)
        )
        board_pt = target_slots[min(board_idx, len(target_slots) - 1)]
        src = self.layout.point_to_px(bench_pt, snap.frame_width, snap.frame_height)
        dst = self.layout.point_to_px(board_pt, snap.frame_width, snap.frame_height)
        zone = "前排" if frontline else "后台"
        self.client.drag(src, dst, label=f"备战席[{bench_idx}] -> {zone}[{board_idx}]")
        time.sleep(0.25)

    def ensure_auto_battle(self, hotkey: str = "v") -> None:
        self.client.press_key(hotkey, label="确保开启自动战斗")

    def click_safe_blank(self, snap: GameSnapshot, label: str = "点击空白处继续") -> None:
        cx, cy = self._fallback_px("blank_safe_click", snap.frame_width, snap.frame_height)
        self.client.click(cx, cy, label=label)
