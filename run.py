from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running directly via `python run.py` without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cw_auto.calibrator import LayoutCalibratorApp, run_one_shot_inspect
from cw_auto.config_loader import ConfigBundle
from cw_auto.gui import ControlPanelApp
from cw_auto.runner import CurrencyWarsRunner


def setup_console_logging(verbose: bool = False, log_file: Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="崩坏：星穹铁道「货币战争·入画奇航」(S2) 1600×900 全自动托管程序"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="启动可视化控制面板（默认）")

    p_start = sub.add_parser("start", help="以命令行模式直接启动托管")
    p_start.add_argument(
        "--team",
        default=None,
        help="攻略广场实时方案: live:1..live:10 (默认 live:1) 或 live:<攻略ID>",
    )
    p_start.add_argument(
        "--mode",
        choices=["rank_a8", "collection"],
        default=None,
        help="运行模式: rank_a8 (冲A8-20职级) | collection (图鉴/未收录优先)",
    )
    p_start.add_argument("--dry-run", action="store_true", help="只识别画面和打印决策，不执行任何键鼠操作")
    p_start.add_argument("--max-runs", type=int, default=None, help="最大自动局数（0为无限）")
    p_start.add_argument("--max-seconds", type=float, default=None, help="可选：最长运行秒数（适合自动测试）")
    p_start.add_argument("--save-debug", action="store_true", help="保存状态切换调试标注图到 logs/debug/")
    p_start.add_argument("-v", "--verbose", action="store_true", help="打印详细调试日志")

    p_inspect = sub.add_parser("inspect", help="单帧截取 1600×900 窗口并运行 OCR 诊断")
    p_inspect.add_argument("--team", default=None, help="用于匹配商店角色名的阵容ID")
    p_inspect.add_argument("--image", type=Path, default=None, help="可选：直接分析本地截图文件")

    p_cal = sub.add_parser("calibrate", help="打开 1600×900 可视化 ROI 坐标校准器")
    p_cal.add_argument("--image", type=Path, default=None, help="可选：加载本地截图校准")

    p_live = sub.add_parser("list-live", help="实时查询官方攻略广场收藏/喜欢 Top 10 热门主方案")
    p_live.add_argument("--top", type=int, default=10, help="显示前 N 个热门方案（默认 10）")

    args = parser.parse_args()
    bundle = ConfigBundle()

    cmd = args.command or "gui"
    if cmd == "gui":
        ControlPanelApp(bundle).run()
        return

    if cmd == "inspect":
        setup_console_logging()
        _out, report = run_one_shot_inspect(bundle, team_id=args.team, image_path=args.image)
        print(report)
        return

    if cmd == "calibrate":
        setup_console_logging()
        LayoutCalibratorApp(bundle, image_path=args.image).run()
        return

    if cmd == "list-live":
        setup_console_logging()
        summaries = bundle.sync_live_strategy_square(top_n=args.top)
        print(f"\n=== 崩坏：星穹铁道 · 货币战争官方攻略广场 Top {len(summaries)}（按收藏/喜欢实时排名）===")
        for idx, s in enumerate(summaries, 1):
            print(f"  live:{idx:<2d} | {s.display_label(idx)} | ID={s.id}")
        print("\n启动示例: python run.py start --team live:1 --mode rank_a8\n")
        return

    if cmd == "start":
        setup_console_logging(verbose=args.verbose, log_file=bundle.root / "logs" / "runner.log")
        if args.mode:
            bundle.settings.runtime.mode = args.mode
        if args.dry_run:
            bundle.settings.runtime.dry_run = True
        if args.max_runs is not None:
            bundle.settings.runtime.max_runs = args.max_runs
        if args.save_debug:
            bundle.settings.runtime.save_debug_frames = True
        team = bundle.get_team(args.team)
        runner = CurrencyWarsRunner(bundle=bundle, team=team)
        runner.run_forever(max_seconds=args.max_seconds)


if __name__ == "__main__":
    main()
