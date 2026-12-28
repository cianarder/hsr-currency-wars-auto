from __future__ import annotations

import logging
import queue
import threading
import tkinter as tk
import webbrowser
from tkinter import messagebox, scrolledtext, ttk
from typing import Optional

from cw_auto.ai_fallback import AIFallbackAdvisor
from cw_auto.calibrator import LayoutCalibratorApp, run_one_shot_inspect
from cw_auto.config_loader import ConfigBundle
from cw_auto.models import AIFallbackConfig, GameSnapshot, RunStats
from cw_auto.runner import CurrencyWarsRunner
from cw_auto.strategy_square import STRATEGY_SQUARE_URL, LiveLineupSummary, format_count_zh
from cw_auto.win32_client import VK_MAP, is_admin, relaunch_as_admin


class _QueueLogHandler(logging.Handler):
    def __init__(self, log_queue: "queue.Queue[str]") -> None:
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.log_queue.put_nowait(self.format(record))
        except Exception:
            pass


class ControlPanelApp:
    """Lightweight Tkinter GUI panel for controlling the Currency Wars pilot."""

    def __init__(self, bundle: ConfigBundle) -> None:
        self.bundle = bundle
        self.runner: Optional[CurrencyWarsRunner] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.log_queue: "queue.Queue[str]" = queue.Queue()

        self.root = tk.Tk()
        self.root.title("崩坏：星穹铁道 · 货币战争「入画奇航」全自动托管 (1600×900)")
        self.root.geometry("880x760")
        self.root.configure(bg="#181a20")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_logging()
        self._live_summary_map: dict[str, LiveLineupSummary] = {}
        self._saved_state: dict = self.bundle.load_gui_state()
        self._custom_restored: bool = False
        self._gui_exit_event = threading.Event()
        self._build_ui()
        self._poll_logs()
        self._start_global_start_hotkey_listener()
        self._refresh_live_plans_async()

    def _setup_logging(self) -> None:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
        handler = _QueueLogHandler(self.log_queue)
        handler.setFormatter(fmt)

        log_file = self.bundle.root / "logs" / "runner.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)

        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(handler)
        root_logger.addHandler(file_handler)

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        main = ttk.Frame(self.root, padding=12)
        main.pack(fill=tk.BOTH, expand=True)

        # Admin privilege banner (crucial for clicking elevated StarRail.exe on Windows)
        if not is_admin():
            warn_bar = tk.Frame(main, bg="#4a1d1d", padx=8, pady=6)
            warn_bar.pack(fill=tk.X, pady=(0, 8))
            tk.Label(
                warn_bar,
                text="⚠ 当前为普通权限：《崩坏：星穹铁道》需要管理员权限才能响应模拟点击！",
                bg="#4a1d1d",
                fg="#ffd6d6",
                font=("Microsoft YaHei UI", 9, "bold"),
            ).pack(side=tk.LEFT)
            ttk.Button(warn_bar, text="🛡 以管理员身份重启", command=self._relaunch_admin).pack(side=tk.RIGHT)

        # Config section
        cfg_box = ttk.LabelFrame(main, text="托管配置（标准博弈 A8-20 冲职级 / 全星琼收集）", padding=10)
        cfg_box.pack(fill=tk.X, pady=(0, 8))

        # Row 1: Dynamic Live Strategy Square Top 10 Team Selection (100% live, no local presets)
        row1 = ttk.Frame(cfg_box)
        row1.pack(fill=tk.X, pady=4)
        ttk.Label(row1, text="主方案选择：").pack(side=tk.LEFT)
        self._team_map: dict[str, str] = {}
        placeholder = "🌐 正在加载官方攻略广场 Top 10 热门方案..."
        self.team_var = tk.StringVar(value=placeholder)
        self.team_combo = ttk.Combobox(row1, textvariable=self.team_var, values=[placeholder], state="readonly", width=54)
        self.team_combo.pack(side=tk.LEFT, padx=6, fill=tk.X, expand=True)
        self.team_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_plan_selected())
        self.refresh_live_btn = ttk.Button(
            row1, text="🔄 刷新攻略广场 Top10", command=self._refresh_live_plans_async
        )
        self.refresh_live_btn.pack(side=tk.RIGHT, padx=(4, 0))

        # Row 1b: Custom Strategy Square Import (URL / 24-char ID / ##share_code## / rank / keyword) + Strategy Square Link
        row1b = ttk.Frame(cfg_box)
        row1b.pack(fill=tk.X, pady=(4, 2))
        ttk.Label(row1b, text="自定义攻略：").pack(side=tk.LEFT)
        self._custom_placeholder = "粘贴攻略网址 / 24位编号 / ##攻略码## / 关键词(如流萤、遐蝶)"
        self.custom_plan_var = tk.StringVar(value="")
        self.custom_entry = ttk.Entry(
            row1b, textvariable=self.custom_plan_var, width=42, font=("Microsoft YaHei UI", 9)
        )
        self.custom_entry.pack(side=tk.LEFT, padx=(6, 4), fill=tk.X, expand=True, ipady=2)
        self.custom_entry.bind("<Return>", lambda _e: self._import_custom_plan_async())

        # True HTML-style placeholder strictly clipped inside Entry inner borders (never overlaps border!)
        self.custom_placeholder_lbl = tk.Label(
            self.custom_entry,
            text=self._custom_placeholder,
            fg="#8a96a3",
            bg="#ffffff",
            bd=0,
            highlightthickness=0,
            padx=0,
            pady=0,
            cursor="xterm",
            font=("Microsoft YaHei UI", 9),
        )
        self.custom_placeholder_lbl.place(x=6, rely=0.5, anchor="w", relheight=1.0, height=-6)
        self.custom_placeholder_lbl.bind("<Button-1>", lambda _e: self.custom_entry.focus_set())
        self.custom_plan_var.trace_add("write", lambda *_: self._sync_custom_placeholder())

        self.import_custom_btn = ttk.Button(
            row1b, text="📥 加载编号/链接", command=self._import_custom_plan_async
        )
        self.import_custom_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.square_link_lbl = tk.Label(
            row1b,
            text="🌐 打开官方攻略广场 ↗",
            fg="#3b82f6",
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "underline"),
        )
        self.square_link_lbl.pack(side=tk.RIGHT, padx=(4, 2))
        self.square_link_lbl.bind("<Button-1>", lambda _e: self._open_strategy_square())

        self.plan_info_var = tk.StringVar(value="🌐 正在后台搜索官方攻略广场（按收藏/喜欢实时排名 Top 10）...")
        ttk.Label(cfg_box, textvariable=self.plan_info_var, foreground="#5b7fa6").pack(anchor=tk.W, pady=(2, 4))

        # Row 2: Mode & flags (restored from config/gui_state.json if previously saved)
        row2 = ttk.Frame(cfg_box)
        row2.pack(fill=tk.X, pady=4)
        ttk.Label(row2, text="运行模式：").pack(side=tk.LEFT)
        self.mode_var = tk.StringVar(
            value=str(self._saved_state.get("mode", self.bundle.settings.runtime.mode))
        )
        ttk.Radiobutton(
            row2,
            text="标准博弈冲 A8-20（稳血≥70拿+3）",
            variable=self.mode_var,
            value="rank_a8",
            command=self._save_gui_state,
        ).pack(side=tk.LEFT, padx=6)
        ttk.Radiobutton(
            row2,
            text="图鉴与羁绊链路优先（未收录加权）",
            variable=self.mode_var,
            value="collection",
            command=self._save_gui_state,
        ).pack(side=tk.LEFT, padx=6)

        row3 = ttk.Frame(cfg_box)
        row3.pack(fill=tk.X, pady=4)
        self.dry_run_var = tk.BooleanVar(
            value=bool(self._saved_state.get("dry_run", self.bundle.settings.runtime.dry_run))
        )
        self.loop_var = tk.BooleanVar(
            value=bool(
                self._saved_state.get("auto_restart_loop", self.bundle.settings.runtime.auto_restart_loop)
            )
        )
        self.debug_img_var = tk.BooleanVar(
            value=bool(
                self._saved_state.get("save_debug_frames", self.bundle.settings.runtime.save_debug_frames)
            )
        )
        self.auto_minimize_var = tk.BooleanVar(
            value=bool(self._saved_state.get("auto_minimize", True))
        )
        ttk.Checkbutton(
            row3, text="Dry-Run 诊断（只看不点）", variable=self.dry_run_var, command=self._save_gui_state
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(
            row3, text="自动循环下一局", variable=self.loop_var, command=self._save_gui_state
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(
            row3, text="保存调试截图", variable=self.debug_img_var, command=self._save_gui_state
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Checkbutton(
            row3,
            text="启动时自动最小化面板（防遮挡游戏）",
            variable=self.auto_minimize_var,
            command=self._save_gui_state,
        ).pack(side=tk.LEFT)

        # AI Fallback Section (DeepSeek Flash VLM + Auto-Learned Local Rules)
        ai_cfg = self.bundle.settings.ai_fallback
        ai_box = ttk.LabelFrame(
            main,
            text="🤖 AI 卡点托底（仅在未知弹窗/死循环卡住时唤醒 DeepSeek Flash 研判脱困，并自动沉淀本地规则）",
            padding=8,
        )
        ai_box.pack(fill=tk.X, pady=(0, 8))

        ai_row1 = ttk.Frame(ai_box)
        ai_row1.pack(fill=tk.X, pady=(0, 4))
        self.ai_enabled_var = tk.BooleanVar(
            value=bool(self._saved_state.get("ai_enabled", ai_cfg.enabled))
        )
        self.ai_learn_var = tk.BooleanVar(
            value=bool(self._saved_state.get("ai_auto_learn", ai_cfg.auto_learn_rules))
        )
        self.ai_model_var = tk.StringVar(
            value=str(self._saved_state.get("ai_model", ai_cfg.model) or "deepseek-flash")
        )
        self.ai_base_var = tk.StringVar(
            value=str(self._saved_state.get("ai_api_base", ai_cfg.api_base) or "https://api.deepseek.com/v1")
        )
        self.ai_key_var = tk.StringVar(
            value=str(self._saved_state.get("ai_api_key", ai_cfg.api_key) or "")
        )
        ttk.Checkbutton(
            ai_row1, text="启用 AI 卡点托底", variable=self.ai_enabled_var, command=self._save_gui_state
        ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(
            ai_row1, text="脱困后自动记住规则", variable=self.ai_learn_var, command=self._save_gui_state
        ).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(ai_row1, text="模型：").pack(side=tk.LEFT)
        ai_model_entry = ttk.Entry(ai_row1, textvariable=self.ai_model_var, width=18)
        ai_model_entry.pack(side=tk.LEFT, padx=(4, 10))
        ai_model_entry.bind("<FocusOut>", lambda _e: self._save_gui_state())
        self.ai_test_btn = ttk.Button(ai_row1, text="🔗 测试连接", command=self._test_ai_connection_async)
        self.ai_test_btn.pack(side=tk.RIGHT)
        ttk.Button(
            ai_row1, text="📂 查看规则库", command=self._open_screen_rules_file
        ).pack(side=tk.RIGHT, padx=(0, 6))

        ai_row2 = ttk.Frame(ai_box)
        ai_row2.pack(fill=tk.X)
        ttk.Label(ai_row2, text="API Key：").pack(side=tk.LEFT)
        self._ai_key_hidden = True
        self.ai_key_entry = ttk.Entry(ai_row2, textvariable=self.ai_key_var, show="*", width=34)
        self.ai_key_entry.pack(side=tk.LEFT, padx=(4, 4), fill=tk.X, expand=True)
        self.ai_key_entry.bind("<FocusOut>", lambda _e: self._save_gui_state())
        self.ai_toggle_key_btn = ttk.Button(ai_row2, text="显示", width=5, command=self._toggle_ai_key_visibility)
        self.ai_toggle_key_btn.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(ai_row2, text="接口：").pack(side=tk.LEFT)
        ai_base_entry = ttk.Entry(ai_row2, textvariable=self.ai_base_var, width=28)
        ai_base_entry.pack(side=tk.LEFT, padx=(4, 0))
        ai_base_entry.bind("<FocusOut>", lambda _e: self._save_gui_state())

        # Status dashboard
        hk_start = self.bundle.settings.safety.start_hotkey
        hk_stop = self.bundle.settings.safety.emergency_stop_hotkey
        hk_pause = self.bundle.settings.safety.pause_toggle_hotkey
        stat_box = ttk.LabelFrame(
            main,
            text=f"实时状态监控（全局启动: {hk_start} | 急停: {hk_stop} | 暂停/恢复: {hk_pause}）",
            padding=10,
        )
        stat_box.pack(fill=tk.X, pady=(0, 8))
        self.state_var = tk.StringVar(value="状态: 待机 | 位面: - | 血量: - | 金币: - | 等级: -")
        self.stats_var = tk.StringVar(value="累计对局: 0 | +3(≥70血): 0 | +2: 0 | +1: 0 | 失败(不掉段): 0")
        ttk.Label(stat_box, textvariable=self.state_var, font=("Microsoft YaHei UI", 10, "bold")).pack(anchor=tk.W)
        ttk.Label(stat_box, textvariable=self.stats_var).pack(anchor=tk.W, pady=(4, 0))

        # Action buttons
        btn_row = ttk.Frame(main)
        btn_row.pack(fill=tk.X, pady=(0, 8))
        self.start_btn = ttk.Button(
            btn_row, text=f"▶ 开始托管 ({hk_start})", command=self._start_runner, state=tk.DISABLED
        )
        self.start_btn.pack(side=tk.LEFT, padx=4)
        self.pause_btn = ttk.Button(
            btn_row, text=f"⏸ 暂停 ({hk_pause})", command=self._toggle_pause_runner, state=tk.DISABLED
        )
        self.pause_btn.pack(side=tk.LEFT, padx=4)
        self.stop_btn = ttk.Button(
            btn_row, text=f"■ 紧急停止 ({hk_stop})", command=self._stop_runner, state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_row, text="📷 一键 1600×900 截图诊断", command=self._inspect_once).pack(side=tk.LEFT, padx=12)
        ttk.Button(btn_row, text="📐 打开坐标校准器", command=self._open_calibrator).pack(side=tk.LEFT, padx=4)

        # Log console
        log_box = ttk.LabelFrame(main, text="运行日志", padding=6)
        log_box.pack(fill=tk.BOTH, expand=True)
        self.log_text = scrolledtext.ScrolledText(
            log_box,
            wrap=tk.WORD,
            height=18,
            bg="#111318",
            fg="#d8dee9",
            font=("Consolas", 9),
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _sync_custom_placeholder(self) -> None:
        if self.custom_plan_var.get():
            self.custom_placeholder_lbl.place_forget()
        else:
            self.custom_placeholder_lbl.place(x=6, rely=0.5, anchor="w", relheight=1.0, height=-6)

    def _open_strategy_square(self) -> None:
        webbrowser.open(STRATEGY_SQUARE_URL)
        logging.info("已在浏览器打开官方攻略广场：%s", STRATEGY_SQUARE_URL)

    def _import_custom_plan_async(self) -> None:
        raw = self.custom_plan_var.get().strip()
        if not raw:
            messagebox.showinfo(
                "请输入攻略信息",
                "请先粘贴来自官方攻略广场的任意一种：\n"
                "• 攻略详情页网址（含 #/lineup/编号）\n"
                "• 24 位攻略编号（例如 6ae2e8a44dedc0ec578a8fb5）\n"
                "• 游戏内 ##攻略码##\n"
                "• 阵容关键词（例如 遐蝶、流萤）或排名序号（例如 #15）",
            )
            return
        self.import_custom_btn.configure(state=tk.DISABLED)
        self.plan_info_var.set(f"🔎 正在从官方攻略广场检索并加载「{raw[:36]}」...")

        def _fetch_custom() -> None:
            try:
                summary, _cfg = self.bundle.load_custom_live_plan(raw, timeout=12.0)
                self.root.after(0, lambda: self._apply_custom_plan(summary))
            except Exception as exc:
                logging.warning("加载自定义攻略失败 (%s): %s", raw, exc)
                self.root.after(
                    0,
                    lambda: (
                        self.import_custom_btn.configure(state=tk.NORMAL),
                        self._update_plan_preview(),
                        messagebox.showwarning("加载自定义攻略失败", str(exc)),
                    ),
                )

        threading.Thread(target=_fetch_custom, daemon=True, name="CustomGuideImport").start()

    def _on_plan_selected(self) -> None:
        self._update_plan_preview()
        self._save_gui_state()

    def _save_gui_state(self) -> None:
        lbl = self.team_var.get()
        summary = self._live_summary_map.get(lbl)
        state = {
            "mode": self.mode_var.get(),
            "dry_run": bool(self.dry_run_var.get()),
            "auto_restart_loop": bool(self.loop_var.get()),
            "save_debug_frames": bool(self.debug_img_var.get()),
            "auto_minimize": bool(self.auto_minimize_var.get()),
            "selected_lineup_id": summary.id if summary is not None else self._saved_state.get("selected_lineup_id", ""),
            "selected_is_custom": lbl.startswith("📌 [自定义]") if summary is not None else bool(self._saved_state.get("selected_is_custom", False)),
            "ai_enabled": bool(self.ai_enabled_var.get()),
            "ai_auto_learn": bool(self.ai_learn_var.get()),
            "ai_model": self.ai_model_var.get().strip() or "deepseek-flash",
            "ai_api_base": self.ai_base_var.get().strip() or "https://api.deepseek.com/v1",
            "ai_api_key": self.ai_key_var.get().strip(),
        }
        self._saved_state = state
        try:
            self.bundle.save_gui_state(state)
        except Exception as exc:
            logging.warning("保存 GUI 配置状态失败: %s", exc)

    def _apply_custom_plan(self, summary: LiveLineupSummary, *, persist: bool = True) -> None:
        pace_tag = f" [{'/'.join(summary.pace_labels)}]" if summary.pace_labels else ""
        custom_lbl = (
            f"📌 [自定义] {summary.title}{pace_tag} "
            f"(收藏{format_count_zh(summary.favour_count)} / 喜欢{format_count_zh(summary.like_count)})"
        )
        # Put custom plan at the top of dropdown without duplicating the same team_id
        new_map: dict[str, str] = {custom_lbl: summary.team_id}
        new_summary_map: dict[str, LiveLineupSummary] = {custom_lbl: summary}
        for lbl, tid in self._team_map.items():
            if tid == summary.team_id or lbl == custom_lbl:
                continue
            new_map[lbl] = tid
            if lbl in self._live_summary_map:
                new_summary_map[lbl] = self._live_summary_map[lbl]

        self._team_map = new_map
        self._live_summary_map = new_summary_map
        self.team_combo.configure(values=list(new_map.keys()))
        self.team_var.set(custom_lbl)
        self.import_custom_btn.configure(state=tk.NORMAL)
        if not (self.worker_thread and self.worker_thread.is_alive()):
            self.start_btn.configure(state=tk.NORMAL)
        self._update_plan_preview()
        if persist:
            self._save_gui_state()
        logging.info("已成功加载自定义攻略广场方案：%s (ID=%s)", summary.title, summary.id)

    def _current_team_id(self) -> Optional[str]:
        return self._team_map.get(self.team_var.get())

    def _refresh_live_plans_async(self) -> None:
        self.refresh_live_btn.configure(state=tk.DISABLED)
        if not self._live_summary_map:
            self.start_btn.configure(state=tk.DISABLED)
        self.plan_info_var.set("🌐 正在后台搜索官方攻略广场（按收藏/喜欢实时排名 Top 10）...")

        def _fetch() -> None:
            try:
                summaries = self.bundle.sync_live_strategy_square(top_n=10, timeout=10.0)
                self.root.after(0, lambda: self._apply_live_plans(summaries))
            except Exception as exc:
                logging.warning("拉取攻略广场 Top 10 失败: %s", exc)
                self.root.after(
                    0,
                    lambda: (
                        self.plan_info_var.set(f"⚠ 无法连接官方攻略广场，请检查网络后点击「刷新攻略广场 Top10」重试：{exc}"),
                        self.refresh_live_btn.configure(state=tk.NORMAL),
                    ),
                )

        threading.Thread(target=_fetch, daemon=True, name="LiveGuideSync").start()

    def _apply_live_plans(self, summaries: list[LiveLineupSummary]) -> None:
        new_map: dict[str, str] = {}
        self._live_summary_map.clear()
        for rank, s in enumerate(summaries, 1):
            lbl = s.display_label(rank)
            new_map[lbl] = s.team_id
            self._live_summary_map[lbl] = s

        self._team_map = new_map
        labels = list(new_map.keys())
        self.team_combo.configure(values=labels)

        saved_lid = str(self._saved_state.get("selected_lineup_id") or "").strip()
        matched_lbl = next(
            (lbl for lbl, s in self._live_summary_map.items() if s.id == saved_lid),
            None,
        )
        if matched_lbl:
            self.team_var.set(matched_lbl)
        elif labels:
            self.team_var.set(labels[0])

        if labels and not (self.worker_thread and self.worker_thread.is_alive()):
            self.start_btn.configure(state=tk.NORMAL)
        self.refresh_live_btn.configure(state=tk.NORMAL)
        self._update_plan_preview()
        logging.info("已更新主方案列表：官方攻略广场 Top %d 实时方案已就绪，请任选后启动！", len(summaries))

        # If user's last selected plan was a custom lineup outside Top 10, auto-restore it once!
        if saved_lid and not matched_lbl and not self._custom_restored:
            self._custom_restored = True

            def _restore_custom() -> None:
                try:
                    summary, _cfg = self.bundle.load_custom_live_plan(saved_lid, timeout=10.0)
                    self.root.after(0, lambda: self._apply_custom_plan(summary, persist=False))
                except Exception as exc:
                    logging.warning("自动恢复上次自定义方案失败 (%s): %s", saved_lid, exc)

            threading.Thread(target=_restore_custom, daemon=True, name="RestoreCustomPlan").start()

    def _update_plan_preview(self) -> None:
        lbl = self.team_var.get()
        summary = self._live_summary_map.get(lbl)
        if summary is not None:
            pace = "/".join(summary.pace_labels) if summary.pace_labels else "智能节奏"
            ver = f"v{summary.version}" if summary.version else ""
            self.plan_info_var.set(
                f"✅ 攻略广场实时方案 | 作者: {summary.author or '官方推荐'} | {ver} {pace} | "
                f"收藏 {format_count_zh(summary.favour_count)} · 喜欢 {format_count_zh(summary.like_count)}（其余角色自动查游戏内官方推荐）"
            )

    def _open_screen_rules_file(self) -> None:
        import os

        rules_path = self.bundle.root / "config" / "screen_rules.json"
        if not rules_path.exists():
            messagebox.showinfo("规则库尚未创建", f"将在首次运行时自动创建：\n{rules_path}")
            return
        try:
            os.startfile(str(rules_path))  # type: ignore[attr-defined]
            logging.info("已打开统一规则库（编辑保存后下一帧自动热更新，无需重启）：%s", rules_path)
        except Exception as exc:
            messagebox.showwarning("无法打开规则文件", str(exc))

    def _toggle_ai_key_visibility(self) -> None:
        self._ai_key_hidden = not self._ai_key_hidden
        self.ai_key_entry.configure(show="*" if self._ai_key_hidden else "")
        self.ai_toggle_key_btn.configure(text="显示" if self._ai_key_hidden else "隐藏")

    def _apply_ai_settings_to_bundle(self) -> AIFallbackConfig:
        ai_cfg = self.bundle.settings.ai_fallback
        ai_cfg.enabled = bool(self.ai_enabled_var.get())
        ai_cfg.auto_learn_rules = bool(self.ai_learn_var.get())
        ai_cfg.model = self.ai_model_var.get().strip() or "deepseek-flash"
        ai_cfg.api_base = self.ai_base_var.get().strip() or "https://api.deepseek.com/v1"
        ai_cfg.api_key = self.ai_key_var.get().strip()
        return ai_cfg

    def _test_ai_connection_async(self) -> None:
        self._save_gui_state()
        cfg = self._apply_ai_settings_to_bundle()
        self.ai_test_btn.configure(state=tk.DISABLED, text="测试中...")

        def _probe() -> None:
            advisor = AIFallbackAdvisor(cfg, self.bundle.root)
            ok, msg = advisor.test_connection()
            self.root.after(
                0,
                lambda: (
                    self.ai_test_btn.configure(state=tk.NORMAL, text="🔗 测试连接"),
                    logging.info("[AI托底测试] %s", msg) if ok else logging.warning("[AI托底测试] %s", msg),
                    messagebox.showinfo("AI 托底连接成功", msg) if ok else messagebox.showwarning("AI 托底连接失败", msg),
                ),
            )

        threading.Thread(target=_probe, daemon=True, name="AITestConn").start()

    def _start_runner(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return
        if not self.dry_run_var.get() and not is_admin():
            ans = messagebox.askyesno(
                "需要管理员权限",
                "检测到《崩坏：星穹铁道》以管理员权限运行。\n"
                "当前普通权限无法向游戏发送任何鼠标点击或按键！\n\n"
                "是否立即以【管理员身份重启】本控制面板？",
            )
            if ans:
                self._relaunch_admin()
            return

        self.bundle.settings.runtime.mode = self.mode_var.get()
        self.bundle.settings.runtime.dry_run = self.dry_run_var.get()
        self.bundle.settings.runtime.auto_restart_loop = self.loop_var.get()
        self.bundle.settings.runtime.save_debug_frames = self.debug_img_var.get()
        ai_cfg = self._apply_ai_settings_to_bundle()
        self._save_gui_state()
        if ai_cfg.enabled and not (ai_cfg.api_key or "").strip():
            logging.info("已勾选 AI 卡点托底（将尝试读取环境变量 DEEPSEEK_API_KEY）。")

        try:
            selected_lbl = self.team_var.get()
            if selected_lbl in self._live_summary_map:
                team = self.bundle.resolve_live_team(self._live_summary_map[selected_lbl])
            else:
                tid = self._current_team_id()
                if not tid:
                    messagebox.showwarning("尚未加载主方案", "请等待官方攻略广场 Top 10 加载完成，或点击「🔄 刷新攻略广场 Top10」。")
                    return
                team = self.bundle.get_team(tid)
        except Exception as exc:
            messagebox.showerror("加载主方案失败", f"无法加载所选主方案：\n{exc}")
            return
        self.runner = CurrencyWarsRunner(
            bundle=self.bundle,
            team=team,
            on_snapshot=self._on_runner_snapshot,
        )
        self.runner.safety.on_pause_toggle = lambda paused: self.root.after(0, lambda: self._on_pause_changed(paused))
        self.start_btn.configure(state=tk.DISABLED)
        self.pause_btn.configure(state=tk.NORMAL, text="⏸ 暂停 (F9)")
        self.stop_btn.configure(state=tk.NORMAL)

        def _worker() -> None:
            assert self.runner is not None
            try:
                import time

                # Give minimized GUI window a moment to get out of the way before first capture
                time.sleep(0.35)
                self.runner.run_forever()
            finally:
                self.root.after(0, self._on_runner_stopped)

        if self.auto_minimize_var.get():
            self.root.iconify()

        self.worker_thread = threading.Thread(target=_worker, daemon=True, name="CWRunner")
        self.worker_thread.start()

    def _relaunch_admin(self) -> None:
        if relaunch_as_admin():
            self._on_close()
        else:
            messagebox.showwarning("权限提升取消", "未获取管理员权限，请手动右键终端「以管理员身份运行」。")

    def _toggle_pause_runner(self) -> None:
        if not self.runner:
            return
        new_paused = not self.runner.safety.paused
        self.runner.safety.paused = new_paused
        if not new_paused:
            self.runner.safety._last_bot_cursor = None
        logging.warning("已手动%s托管（快捷键: F9）", "暂停" if new_paused else "恢复")
        self._on_pause_changed(new_paused)

    def _on_pause_changed(self, paused: bool) -> None:
        if paused:
            self.pause_btn.configure(text="▶ 继续 (F9)")
            self.state_var.set("状态: ⏸ 已暂停（按 F9 或点击「继续」恢复托管）")
        else:
            self.pause_btn.configure(text="⏸ 暂停 (F9)")

    def _stop_runner(self) -> None:
        if self.runner:
            self.runner.stop()

    def _on_runner_stopped(self) -> None:
        self.start_btn.configure(state=tk.NORMAL)
        self.pause_btn.configure(state=tk.DISABLED, text="⏸ 暂停 (F9)")
        self.stop_btn.configure(state=tk.DISABLED)
        try:
            self.root.deiconify()
        except Exception:
            pass

    def _on_runner_snapshot(self, snap: GameSnapshot, stats: RunStats, _msg: str) -> None:
        state_str = (
            f"状态: {snap.state.value} | 位面: {snap.stage_text or '-'} | "
            f"血量: {snap.hp if snap.hp is not None else '-'} | "
            f"金币: {snap.gold if snap.gold is not None else '-'} | "
            f"等级: {snap.level if snap.level is not None else '-'}"
        )
        stats_str = (
            f"累计对局: {stats.runs_completed} | +3(≥70血): {stats.runs_plus3} | "
            f"+2: {stats.runs_plus2} | +1: {stats.runs_plus1} | 失败(不掉段): {stats.runs_failed}"
        )
        self.root.after(0, lambda: (self.state_var.set(state_str), self.stats_var.set(stats_str)))

    def _inspect_once(self) -> None:
        try:
            import time

            self.root.iconify()
            self.root.update()
            time.sleep(0.3)
            _path, report = run_one_shot_inspect(self.bundle, team_id=self._current_team_id())
            self.root.deiconify()
            logging.info("单帧诊断完成:\n%s", report)
            messagebox.showinfo("1600×900 诊断完成", report)
        except Exception as exc:
            self.root.deiconify()
            messagebox.showwarning("诊断失败", str(exc))

    def _open_calibrator(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("提示", "请先停止托管再打开坐标校准器。")
            return
        self.root.withdraw()
        try:
            app = LayoutCalibratorApp(self.bundle)
            app.run()
        finally:
            self.root.deiconify()

    def _poll_logs(self) -> None:
        while True:
            try:
                line = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self.log_text.insert(tk.END, line + "\n")
            self.log_text.see(tk.END)
        self.root.after(150, self._poll_logs)

    def _start_global_start_hotkey_listener(self) -> None:
        """Listen globally for start_hotkey (default F7) so user can launch hosting from any window."""
        import ctypes
        import time

        hk_name = self.bundle.settings.safety.start_hotkey.upper()
        vk_start = VK_MAP.get(hk_name, 0x76)

        def _poll() -> None:
            user32 = ctypes.windll.user32
            prev_down = False
            while not self._gui_exit_event.is_set():
                down = bool(user32.GetAsyncKeyState(vk_start) & 0x8000)
                if down and not prev_down:
                    if not (self.worker_thread and self.worker_thread.is_alive()) and self._live_summary_map:
                        logging.info("触发全局启动热键 (%s)，开始托管！", hk_name)
                        try:
                            self.root.after(0, self._start_runner)
                        except Exception:
                            break
                prev_down = down
                time.sleep(0.06)

        threading.Thread(target=_poll, daemon=True, name="GlobalStartHotkey").start()

    def _on_close(self) -> None:
        self._save_gui_state()
        self._gui_exit_event.set()
        self._stop_runner()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
