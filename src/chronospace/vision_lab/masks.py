"""Task 004 纯图像/掩码工具：原分辨率裁剪、透明抠图、可视化叠加与坐标映射。

所有坐标约定：
- 归一化框 [x1,y1,x2,y2] 相对“已完成 EXIF 方向校正的原始图像”宽高，范围 0..1；
- 提示点 [x,y] 同样相对已完成方向校正的原始图像；
- 掩码 numpy bool 数组形状 (height, width)，与方向校正后的原始图像逐像素对齐。
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps

CONTEXT_MARGIN_DEFAULT = 0.12


def load_oriented_rgb(path: str | Path) -> Image.Image:
    """读取原图、应用 EXIF 方向并转 RGB；不修改原文件，保持原始分辨率。"""

    with Image.open(path) as opened:
        oriented = ImageOps.exif_transpose(opened)
        return oriented.convert("RGB")


def load_mask(path: str | Path) -> np.ndarray:
    """读取二值掩码 PNG 为 bool 数组 (H, W)。"""

    with Image.open(path) as opened:
        array = np.asarray(opened.convert("L"))
    return array > 127


def mask_png_bytes(mask: np.ndarray) -> bytes:
    if mask.ndim != 2:
        raise ValueError("掩码必须为二维数组")
    image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def save_mask_png(mask: np.ndarray, target: str | Path) -> None:
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(mask_png_bytes(mask))


def mask_bbox_pixels(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """掩码紧致像素框 (x1,y1,x2,y2)，右下为开区间；空掩码返回 None。"""

    if mask.ndim != 2:
        raise ValueError("掩码必须为二维数组")
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mask_bbox_normalized(mask: np.ndarray) -> list[float]:
    height, width = mask.shape
    box = mask_bbox_pixels(mask)
    if box is None:
        raise ValueError("空掩码没有有效边界框")
    x1, y1, x2, y2 = box
    return [round(x1 / width, 6), round(y1 / height, 6), round(x2 / width, 6), round(y2 / height, 6)]


def normalize_box(box: Sequence[float], *, min_side: float = 0.001) -> list[float]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("矩形框必须为 4 个归一化数值 [x1,y1,x2,y2]")
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError) as exc:
        raise ValueError("矩形框坐标必须为数值") from exc
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("矩形框坐标必须为有限数值")
    x1, x2 = sorted((min(1.0, max(0.0, x1)), min(1.0, max(0.0, x2))))
    y1, y2 = sorted((min(1.0, max(0.0, y1)), min(1.0, max(0.0, y2))))
    if x2 - x1 < min_side or y2 - y1 < min_side:
        raise ValueError("矩形框过小或退化")
    return [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]


def normalize_point(point: Sequence[float]) -> list[float]:
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        raise ValueError("提示点必须为 [x,y]")
    try:
        x, y = float(point[0]), float(point[1])
    except (TypeError, ValueError) as exc:
        raise ValueError("提示点坐标必须为数值") from exc
    if not all(math.isfinite(v) for v in (x, y)):
        raise ValueError("提示点坐标必须为有限数值")
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError("提示点坐标必须在 0..1 归一化范围内")
    return [round(x, 6), round(y, 6)]


def expand_box_normalized(box: Sequence[float], margin: float = CONTEXT_MARGIN_DEFAULT) -> list[float]:
    """按框宽高比例向四周扩展，保持原图长宽比，不改变实际像素比例。"""

    x1, y1, x2, y2 = normalize_box(box)
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(float(margin)):
        raise ValueError("扩展边距必须为数值")
    m = max(0.0, float(margin))
    width, height = x2 - x1, y2 - y1
    return normalize_box(
        [x1 - width * m, y1 - height * m, x2 + width * m, y2 + height * m],
        min_side=0.0001,
    )


def _pixel_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = normalize_box(box)
    px1 = max(0, min(width - 1, int(math.floor(x1 * width))))
    py1 = max(0, min(height - 1, int(math.floor(y1 * height))))
    px2 = max(px1 + 1, min(width, int(math.ceil(x2 * width))))
    py2 = max(py1 + 1, min(height, int(math.ceil(y2 * height))))
    return px1, py1, px2, py2


def crop_tight(image_rgb: Image.Image, box: Sequence[float]) -> tuple[Image.Image, list[int]]:
    """按原始矩形框从原始分辨率图像裁剪，不缩放、不拉伸，保持宽高比。"""

    if image_rgb.mode != "RGB":
        image_rgb = image_rgb.convert("RGB")
    width, height = image_rgb.size
    pixel_box = _pixel_box(box, width, height)
    return image_rgb.crop(pixel_box), list(pixel_box)


def crop_context(
    image_rgb: Image.Image,
    box: Sequence[float],
    margin: float = CONTEXT_MARGIN_DEFAULT,
) -> tuple[Image.Image, list[int], list[float]]:
    """扩展矩形裁剪：在原始分辨率图像上保留少量周围环境，不缩放。"""

    expanded = expand_box_normalized(box, margin)
    image, pixel_box = crop_tight(image_rgb, expanded)
    return image, pixel_box, expanded


def make_cutout(image_rgb: Image.Image, mask: np.ndarray) -> tuple[Image.Image, list[int]]:
    """根据掩码生成透明背景 RGBA 抠图；裁剪到掩码紧致框，保持原始像素。"""

    if image_rgb.mode != "RGB":
        image_rgb = image_rgb.convert("RGB")
    width, height = image_rgb.size
    if mask.shape != (height, width):
        raise ValueError(f"掩码尺寸 {mask.shape} 与原图尺寸 {(height, width)} 不一致")
    bbox = mask_bbox_pixels(mask)
    if bbox is None:
        raise ValueError("掩码为空，无法生成透明抠图")
    x1, y1, x2, y2 = bbox
    rgba = image_rgb.convert("RGBA")
    alpha = np.zeros((height, width), dtype=np.uint8)
    alpha[mask.astype(bool)] = 255
    rgba.putalpha(Image.fromarray(alpha, mode="L"))
    return rgba.crop(bbox), list(bbox)


def build_crop_set(
    image_rgb: Image.Image,
    mask: np.ndarray,
    box: Sequence[float],
    *,
    context_margin: float = CONTEXT_MARGIN_DEFAULT,
) -> dict[str, Any]:
    """一次生成三类裁剪（原始框/扩展框/透明抠图），全部基于原始分辨率。"""

    tight, tight_box = crop_tight(image_rgb, box)
    context, context_box, expanded = crop_context(image_rgb, box, context_margin)
    cutout, cutout_box = make_cutout(image_rgb, mask)
    return {
        "tight": {"image": tight, "pixel_box": tight_box, "size": list(tight.size)},
        "context": {
            "image": context,
            "pixel_box": context_box,
            "expanded_box": expanded,
            "margin": float(context_margin),
            "size": list(context.size),
        },
        "cutout": {
            "image": cutout,
            "pixel_box": cutout_box,
            "size": list(cutout.size),
            "mode": "RGBA",
        },
    }


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.strip().lstrip("#")
    if len(value) != 6:
        return 37, 99, 235
    try:
        return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    except ValueError:
        return 37, 99, 235


def render_mask_overlays(
    mask: np.ndarray,
    color: str,
    preview_size: tuple[int, int],
    *,
    fill_alpha: int = 92,
    contour_alpha: int = 255,
) -> tuple[bytes, bytes]:
    """为画布生成与预览图同尺寸的半透明填充与轮廓 PNG 字节（不写磁盘）。

    掩码来自原始分辨率，用最近邻缩放到预览尺寸，坐标与预览图逐像素对应。
    """

    if mask.ndim != 2:
        raise ValueError("掩码必须为二维数组")
    preview_w, preview_h = int(preview_size[0]), int(preview_size[1])
    if preview_w < 1 or preview_h < 1:
        raise ValueError("预览尺寸必须为正")
    rgb = _hex_to_rgb(color)
    resized = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(
        (preview_w, preview_h), Image.Resampling.NEAREST
    )
    arr = np.asarray(resized) > 127
    fill = np.zeros((preview_h, preview_w, 4), dtype=np.uint8)
    fill[arr, 0] = rgb[0]
    fill[arr, 1] = rgb[1]
    fill[arr, 2] = rgb[2]
    fill[arr, 3] = max(0, min(255, int(fill_alpha)))
    padded = np.pad(arr, 1, mode="constant", constant_values=False)
    eroded = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    boundary = arr & ~eroded
    # 1 像素外扩，保证缩放/缩小显示时轮廓仍可见。
    thick = boundary.copy()
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        shifted = np.zeros_like(boundary)
        ys = slice(max(0, dy), preview_h + min(0, dy))
        xs = slice(max(0, dx), preview_w + min(0, dx))
        ys_src = slice(max(0, -dy), preview_h + min(0, -dy))
        xs_src = slice(max(0, -dx), preview_w + min(0, -dx))
        shifted[ys, xs] = boundary[ys_src, xs_src]
        thick |= shifted
    contour = np.zeros((preview_h, preview_w, 4), dtype=np.uint8)
    contour[thick, 0] = rgb[0]
    contour[thick, 1] = rgb[1]
    contour[thick, 2] = rgb[2]
    contour[thick, 3] = max(0, min(255, int(contour_alpha)))
    result: list[bytes] = []
    for layer in (fill, contour):
        buffer = io.BytesIO()
        Image.fromarray(layer, mode="RGBA").save(buffer, format="PNG", optimize=False)
        result.append(buffer.getvalue())
    return result[0], result[1]
