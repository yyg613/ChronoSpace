"""合成演示数据：绘制示意场景图并在独立演示数据域中生成版本。

这些图片与观测均为演示/测试用途的合成内容，不是真实照片，也不是算法识别结果。
演示数据只写入演示数据域（``data/database/demo.db`` 与 ``data/images/demo/``）。
"""

from __future__ import annotations

import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from PIL import Image, ImageDraw

from chronospace.config.settings import PROJECT_ROOT, Settings
from chronospace.container import build_container
from chronospace.domain.enums import ViewType
from chronospace.errors import ConflictError, DemoIsolationError, NotFoundError
from chronospace.perception.schema import DetectedObject, parse_observations_json
from chronospace.utils.image_utils import _load_label_font
from chronospace.utils.time import parse_iso_datetime

DEMO_SPACE_NAME = "演示数据 · 宿舍桌面"
DEMO_SPACE_DESCRIPTION = (
    "演示数据域中的合成桌面场景。所有图片与观测均为演示用途，不代表真实识别结果。"
)
DEMO_IMAGE_SIZE = (1280, 800)


@dataclass(frozen=True)
class DemoScenario:
    """一个演示版本的元数据；观测对象来自对应的演示 JSON。"""

    json_file: str
    image_file: str
    view_type: ViewType
    view_id: str
    captured_at: str
    description: str


DEMO_SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        json_file="demo_desk_v1.json",
        image_file="demo_desk_v1.png",
        view_type=ViewType.FIXED,
        view_id="desk-front",
        captured_at="2026-12-24T09:00:00+08:00",
        description="演示：桌面的初始合成状态（4 个物体首次进入记录）",
    ),
    DemoScenario(
        json_file="demo_desk_v2.json",
        image_file="demo_desk_v2.png",
        view_type=ViewType.FIXED,
        view_id="desk-front",
        captured_at="2026-12-25T09:10:00+08:00",
        description="演示：水杯移到右侧，钱包首次出现；钥匙与笔记本本次未观测",
    ),
    DemoScenario(
        json_file="demo_desk_v3.json",
        image_file="demo_desk_v3.png",
        view_type=ViewType.FIXED,
        view_id="desk-front",
        captured_at="2026-12-26T09:05:00+08:00",
        description="演示：钥匙再次被记录，鼠标移动；笔记本仍未观测",
    ),
    DemoScenario(
        json_file="demo_desk_v4_free.json",
        image_file="demo_desk_v4_free.png",
        view_type=ViewType.FREE,
        view_id="side-handheld",
        captured_at="2026-12-26T15:00:00+08:00",
        description="演示：从侧面自由拍摄；不进行位置变化判断",
    ),
)


@dataclass(frozen=True)
class DemoSeedResult:
    """演示数据生成结果。"""

    space_id: UUID
    space_name: str
    snapshot_ids: tuple[UUID, ...]
    versions: tuple[int, ...]
    entity_count: int
    event_type_counts: dict[str, int]


def demo_sample_dir() -> Path:
    """返回项目内置演示 JSON 所在目录。"""

    return PROJECT_ROOT / "data" / "samples"


def ensure_demo_images(sample_dir: Path, *, force: bool = False) -> dict[str, Path]:
    """按演示 JSON 中的检测框绘制合成场景图（确定性、可重复）。

    Args:
        sample_dir: 包含演示 JSON 的目录。
        force: 为 True 时覆盖已有合成图片。

    Returns:
        ``json_file -> 生成图片路径`` 的映射。生成位置为 ``sample_dir/images``。
    """

    images_dir = sample_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}
    for scenario in DEMO_SCENARIOS:
        json_path = sample_dir / scenario.json_file
        if not json_path.is_file():
            raise NotFoundError(f"缺少演示观测文件：{json_path.name}")
        payload = parse_observations_json(json_path.read_text(encoding="utf-8"))
        if not payload.is_demo:
            raise DemoIsolationError(f"演示场景 {scenario.json_file} 未标记 is_demo=true。")
        target = images_dir / scenario.image_file
        if force or not target.exists():
            _draw_demo_scene(payload.objects, scenario, target)
        generated[scenario.json_file] = target
    return generated


def seed_demo(
    settings: Settings,
    *,
    sample_dir: Path | None = None,
    reset: bool = False,
) -> DemoSeedResult:
    """在独立演示数据域中生成演示空间与四个版本。

    Args:
        settings: 必须是 ``data_mode='demo'``；真实数据域调用会被拒绝。
        sample_dir: 演示 JSON/图片目录；默认使用 ``settings.samples_dir``。
        reset: 为 True 时先删除演示数据库与演示图片目录（仅限默认演示路径）。

    Returns:
        生成结果摘要。失败时回滚已创建的演示数据，不留下半成品演示空间。
    """

    if not settings.is_demo:
        raise DemoIsolationError("seed_demo 只允许写入演示数据域，已拒绝在真实数据域运行。")
    resolved_sample_dir = Path(sample_dir) if sample_dir is not None else settings.samples_dir
    if reset:
        _reset_demo_storage(settings)
    ensure_demo_images(resolved_sample_dir)

    container = build_container(settings)
    succeeded = False
    mutated = False
    try:
        if any(space.name == DEMO_SPACE_NAME for space in container.space_service.list_spaces()):
            raise ConflictError(
                "演示数据已存在。如需重建，请运行 scripts/seed_demo.py --reset；"
                "该操作只会重置演示数据域。"
            )
        space = container.space_service.create_space(DEMO_SPACE_NAME, DEMO_SPACE_DESCRIPTION)
        mutated = True
        snapshot_ids: list[UUID] = []
        versions: list[int] = []
        for scenario in DEMO_SCENARIOS:
            raw_json = (resolved_sample_dir / scenario.json_file).read_text(encoding="utf-8")
            image_bytes = (resolved_sample_dir / "images" / scenario.image_file).read_bytes()
            result = container.observation_service.save_from_json(
                space_id=space.id,
                raw_json=raw_json,
                image_bytes=image_bytes,
                filename=scenario.image_file,
                captured_at=parse_iso_datetime(
                    scenario.captured_at, settings.display_timezone
                ),
                description=scenario.description,
                view_type=scenario.view_type,
                view_id=scenario.view_id,
                submission_token=f"demo-seed-{scenario.image_file}",
            )
            snapshot_ids.append(result.snapshot.id)
            versions.append(result.snapshot.version_number)

        dashboard = container.query_service.dashboard(space.id)
        # 汇总该空间全部活动事件的类型计数；每一类都来自真实的基线计算。
        event_types: Counter[str] = Counter()
        with container.database.session_scope() as session:
            from chronospace.storage.repositories import Repositories

            repos = Repositories(session)
            for event in repos.events.list_by_space(space.id, active_only=True):
                event_types[event.event_type.value] += 1
        result_value = DemoSeedResult(
            space_id=space.id,
            space_name=space.name,
            snapshot_ids=tuple(snapshot_ids),
            versions=tuple(versions),
            entity_count=dashboard.entity_count,
            event_type_counts=dict(event_types),
        )
        succeeded = True
        return result_value
    finally:
        container.close()
        if (
            not succeeded
            and mutated
            and settings.database_url is None
            and settings.image_root is None
        ):
            # 清理本次失败可能留下的演示半成品；仅作用于已确认的演示域路径。
            _reset_demo_storage(settings)


def _reset_demo_storage(settings: Settings) -> None:
    """仅删除演示数据库文件与演示图片根目录。"""

    if not settings.is_demo:
        raise DemoIsolationError("拒绝重置真实数据域。")
    if settings.database_url is not None or settings.image_root is not None:
        raise DemoIsolationError(
            "检测到自定义数据库或图片根目录覆盖；--reset 仅允许重置默认演示存储路径，"
            "请手动确认并清理自定义测试目录。"
        )
    database_path = settings.database_path
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = Path(f"{database_path}{suffix}")
        if candidate.exists() and candidate.is_file():
            candidate.unlink()
    image_dir = settings.image_dir
    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)


def _draw_demo_scene(objects: list[DetectedObject], scenario: DemoScenario, target: Path) -> None:
    """绘制带有 DEMO 水印的合成桌面示意图；所有物体绘制在各自检测框内。"""

    width, height = DEMO_IMAGE_SIZE
    background = (232, 226, 215) if scenario.view_type == ViewType.FIXED else (226, 230, 232)
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    # 桌面纹理：克制的水平细线，保持演示图清晰、不干扰检测框。
    for y in range(70, height, 64):
        draw.line([(0, y), (width, y)], fill=(221, 213, 200), width=1)
    draw.rectangle([28, 28, width - 28, height - 28], outline=(198, 190, 176), width=2)
    # 左上角的 DEMO 标识与视角说明。
    title_font = _load_label_font(30)
    small_font = _load_label_font(20)
    draw.rectangle([52, 46, 132, 92], fill=(180, 83, 9))
    draw.text((66, 53), "DEMO", font=small_font, fill=(255, 255, 255))
    view_note = "合成演示图像 · 固定机位" if scenario.view_type == ViewType.FIXED else "合成演示图像 · 自由视角"
    draw.text((150, 55), view_note, font=small_font, fill=(71, 85, 105))

    for item in objects:
        x1, y1, x2, y2 = item.bounding_box
        box = (
            int(round(x1 * width)),
            int(round(y1 * height)),
            int(round(x2 * width)),
            int(round(y2 * height)),
        )
        _draw_object(draw, item.category, box)

    label_font = _load_label_font(22)
    footer = "合成示意场景，仅用于 ChronoSpace 演示；不是真实照片或真实检测结果"
    draw.text((54, height - 62), footer, font=label_font, fill=(100, 116, 139))
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG", optimize=True)


def _draw_object(draw: ImageDraw.ImageDraw, category: str, box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if category == "cup":
        body = [x1 + int(bw * 0.05), y1 + int(bh * 0.08), x2 - int(bw * 0.28), y2]
        draw.rounded_rectangle(body, radius=max(10, int(bw * 0.10)), fill=(248, 248, 244), outline=(100, 116, 139), width=5)
        # 右侧杯把
        draw.arc(
            [x2 - int(bw * 0.50), y1 + int(bh * 0.26), x2 - int(bw * 0.04), y1 + int(bh * 0.68)],
            start=-80,
            end=80,
            fill=(100, 116, 139),
            width=max(6, int(bw * 0.05)),
        )
        # 杯口
        draw.ellipse([body[0] + 4, body[1] + 2, body[2] - 4, body[1] + int(bh * 0.16)], fill=(222, 232, 240), outline=(148, 163, 184), width=3)
    elif category == "mouse":
        draw.rounded_rectangle([x1 + 4, y1 + 5, x2 - 4, y2 - 4], radius=max(24, int(bw * 0.45)), fill=(39, 43, 51), outline=(15, 23, 42), width=5)
        draw.line([(x1 + bw // 2, y1 + int(bh * 0.10)), (x1 + bw // 2, y1 + int(bh * 0.48))], fill=(148, 163, 184), width=4)
        draw.ellipse([x1 + int(bw * 0.43), y1 + int(bh * 0.20), x1 + int(bw * 0.57), y1 + int(bh * 0.38)], fill=(203, 213, 225))
    elif category == "notebook":
        draw.rounded_rectangle([x1 + 3, y1 + 3, x2 - 3, y2 - 3], radius=14, fill=(42, 92, 158), outline=(23, 58, 110), width=4)
        draw.rectangle([x1 + int(bw * 0.08), y1 + 22, x1 + int(bw * 0.15), y2 - 22], fill=(25, 65, 120))
        for offset in (0.30, 0.46, 0.62, 0.78):
            cy = y1 + int(bh * offset)
            draw.line([(x1 + bw * 0.28, cy), (x1 + bw * 0.84, cy)], fill=(147, 180, 220), width=4)
    elif category == "keys":
        draw.ellipse([x1 + 6, y1 + int(bh * 0.22), x1 + int(bw * 0.42), y2 - int(bh * 0.16)], outline=(110, 122, 136), width=7, fill=(226, 232, 240))
        cy = (y1 + y2) // 2
        draw.line([(x1 + int(bw * 0.34), cy), (x2 - 6, cy)], fill=(110, 122, 136), width=11)
        for fraction in (0.68, 0.82, 0.94):
            kx = x1 + int(bw * fraction)
            draw.line([(kx, cy), (kx, cy + int(bh * 0.20))], fill=(110, 122, 136), width=7)
    elif category == "wallet":
        draw.rounded_rectangle([x1 + 3, y1 + 5, x2 - 3, y2 - 3], radius=18, fill=(140, 86, 48), outline=(92, 54, 28), width=5)
        draw.line([(x1 + 12, y1 + int(bh * 0.34)), (x2 - 12, y1 + int(bh * 0.34))], fill=(92, 54, 28), width=4)
        draw.rounded_rectangle([x1 + int(bw * 0.58), y1 + int(bh * 0.48), x1 + int(bw * 0.82), y1 + int(bh * 0.72)], radius=6, fill=(206, 156, 96), outline=(92, 54, 28), width=3)
    else:
        draw.rounded_rectangle([x1 + 3, y1 + 3, x2 - 3, y2 - 3], radius=12, fill=(148, 163, 184), outline=(71, 85, 105), width=4)
