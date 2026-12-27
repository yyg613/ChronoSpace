"""测试辅助函数：独立临时库上的图像、观测与保存封装。"""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from PIL import Image, ImageDraw

from chronospace.domain.enums import ObservationSource, ViewType
from chronospace.perception.schema import DetectedObject

BASE_TIME = datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)


def make_image(seed: int = 0, fmt: str = "PNG", size: tuple[int, int] = (480, 320)) -> bytes:
    """生成内容随 seed 变化的合法测试图片（不是用户照片）。"""

    image = Image.new(
        "RGB",
        size,
        (225 - seed * 7 % 40, 215 - seed * 5 % 35, 205 + seed * 3 % 35),
    )
    draw = ImageDraw.Draw(image)
    draw.rectangle([30 + seed * 5 % 100, 40, 180 + seed * 5 % 100, 200], outline=(30, 60, 110), width=5)
    draw.ellipse([210, 80 + seed * 3 % 80, 360, 230 + seed * 3 % 80], fill=(120 + seed * 9 % 80, 140, 170))
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def make_object(
    label: str,
    category: str = "object",
    box: tuple[float, float, float, float] = (0.1, 0.2, 0.3, 0.5),
    confidence: float = 0.9,
    attributes: dict | None = None,
) -> DetectedObject:
    return DetectedObject(
        label=label,
        category=category,
        attributes=attributes or {},
        bounding_box=list(box),
        confidence=confidence,
    )


class Harness:
    """在给定应用容器上执行常用用例，自动生成唯一令牌、图片与递增时间。"""

    def __init__(self, app) -> None:
        self.app = app
        self.counter = 0

    def next_image(self) -> bytes:
        self.counter += 1
        return make_image(self.counter)

    def next_time(self) -> datetime:
        return BASE_TIME + timedelta(hours=self.counter)

    def save(
        self,
        space_id,
        objects,
        *,
        image_bytes: bytes | None = None,
        captured_at: datetime | None = None,
        description: str = "",
        token: str | None = None,
        view_type: ViewType = ViewType.FIXED,
        view_id: str = "desk-front",
        source: ObservationSource = ObservationSource.MANUAL,
        filename: str | None = None,
        is_demo_payload: bool = False,
    ):
        self.counter += 1
        current = self.counter
        payload = image_bytes if image_bytes is not None else make_image(current)
        return self.app.observation_service.save_snapshot(
            space_id=space_id,
            image_bytes=payload,
            filename=filename or f"test-{current}.png",
            captured_at=captured_at or BASE_TIME + timedelta(hours=current),
            description=description,
            objects=objects,
            source=source,
            view_type=view_type,
            view_id=view_id,
            submission_token=token or f"test-token-{current}-{uuid4().hex}",
            is_demo_payload=is_demo_payload,
        )
