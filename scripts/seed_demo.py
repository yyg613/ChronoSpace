"""在独立的演示数据域中生成演示空间与四个合成版本。

用法：
    .\\.venv\\Scripts\\python.exe scripts\\seed_demo.py --reset

该脚本始终写入默认演示存储 data/database/demo.db 与 data/images/demo/，
不会修改真实数据库 data/database/chronospace.db 或真实图片目录。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chronospace.config.settings import Settings  # noqa: E402
from chronospace.demo import demo_sample_dir, seed_demo  # noqa: E402
from chronospace.errors import ChronoSpaceError  # noqa: E402
from chronospace.utils.logger import configure_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 ChronoSpace 合成演示数据（独立演示域）")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="重建演示数据：只删除演示数据库与演示图片目录",
    )
    args = parser.parse_args(argv)
    # 强制演示数据域并忽略数据库/图片路径覆盖，确保重置与写入都不会触碰真实数据。
    settings = Settings.from_env(data_mode="demo", include_path_overrides=False)
    settings.ensure_directories()
    configure_logging(settings)
    sample_dir = settings.samples_dir if settings.samples_dir.is_dir() else demo_sample_dir()
    try:
        result = seed_demo(settings, sample_dir=sample_dir, reset=args.reset)
    except ChronoSpaceError as exc:
        print(f"生成演示数据失败：{exc}", file=sys.stderr)
        return 1
    print("演示数据生成完成。")
    print(f"空间：{result.space_name}")
    print(f"空间标识：{result.space_id}")
    print(f"版本：{', '.join(f'v{version}' for version in result.versions)}")
    print(f"实体数：{result.entity_count}")
    print("活动事件类型计数（来自实际基线计算）：")
    for event_type in (
        "first_observed",
        "moved",
        "unchanged",
        "not_observed",
        "reappeared",
        "uncertain",
    ):
        print(f"  {event_type}: {result.event_type_counts.get(event_type, 0)}")
    print(f"演示数据库：{settings.database_path}")
    print(f"演示图片目录：{settings.image_dir}")
    print("启动演示界面（PowerShell）：")
    print('  $env:CHRONOSPACE_DATA_MODE = "demo"')
    print("  .\\.venv\\Scripts\\python.exe -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
