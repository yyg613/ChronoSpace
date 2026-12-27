"""本地图片处理工具：严格校验、规范化存储、带检测框的原始证据渲染。

原始上传字节只在内存中短暂处理；写入本地的是重新编码后的 JPG/PNG（自动纠正
EXIF 方向，不保留 GPS/EXIF 元数据）。数据库只保存相对于图片根目录的路径。
"""

from __future__ import annotations

import hashlib
import io
import os
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from chronospace.errors import ImageValidationError

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_IMAGE_PIXELS = 40_000_000


@dataclass(frozen=True)
class PreparedImage:
    """通过校验并完成本地规范化编码的图片。"""

    data: bytes
    sha256: str
    extension: str
    width: int
    height: int


def _to_rgb(image: Image.Image) -> Image.Image:
    """统一转换为 RGB；透明区域合成到白色背景，避免透明 PNG 变黑。"""

    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def prepare_image(data: bytes, filename: str, max_upload_mb: int) -> PreparedImage:
    """校验上传图片并返回可安全落盘的规范化图片。

    Args:
        data: 上传的原始字节。
        filename: 原始文件名，仅用于校验扩展名，绝不直接作为存储路径。
        max_upload_mb: 单张图片大小上限（MB）。

    Raises:
        ImageValidationError: 扩展名、大小、格式、完整性或像素数不合法。
    """

    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError("仅支持 JPG、JPEG、PNG 格式的图片，请重新选择文件。")
    if not data:
        raise ImageValidationError("图片文件为空，无法保存。")
    if len(data) > max_upload_mb * 1024 * 1024:
        raise ImageValidationError(f"图片大小超过 {max_upload_mb} MB 上限，请压缩后重试。")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            detected_format = probe.format
            if detected_format not in {"JPEG", "PNG"}:
                raise ImageValidationError("图片实际格式不是 JPG 或 PNG，请重新导出后再上传。")
            probe.verify()
        with Image.open(io.BytesIO(data)) as opened:
            if getattr(opened, "n_frames", 1) > 1:
                raise ImageValidationError("暂不支持动图（多帧图片），请上传单张 JPG 或 PNG。")
            width, height = opened.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("图片尺寸无效，无法保存。")
            if width * height > MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    f"图片像素数过大（上限 {MAX_IMAGE_PIXELS:,} 像素），请缩小尺寸后重试。"
                )
            opened.load()
            normalized = _to_rgb(ImageOps.exif_transpose(opened))

        buffer = io.BytesIO()
        if detected_format == "JPEG":
            normalized.save(buffer, format="JPEG", quality=92, optimize=True)
            extension = "jpg"
        else:
            normalized.save(buffer, format="PNG", optimize=True)
            extension = "png"
        return PreparedImage(
            data=buffer.getvalue(),
            sha256=hashlib.sha256(data).hexdigest(),
            extension=extension,
            width=normalized.width,
            height=normalized.height,
        )
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("图片无法读取、已损坏或内容不是有效图片，请重新选择文件。") from exc


def validate_relative_path(relative_path: str) -> PurePosixPath:
    """校验数据库中的相对图片路径，阻止绝对路径与目录穿越。"""

    if not isinstance(relative_path, str) or not relative_path.strip() or "\\" in relative_path:
        raise ImageValidationError("图片相对路径不合法，已拒绝读取。")
    if "\x00" in relative_path:
        raise ImageValidationError("图片相对路径包含非法字符，已拒绝读取。")
    path = PurePosixPath(relative_path)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ImageValidationError("图片相对路径不合法，已拒绝读取。")
    if len(path.parts[0]) == 2 and path.parts[0].endswith(":"):
        raise ImageValidationError("数据库中的图片路径不能包含盘符。")
    return path


def resolve_image_path(image_dir: Path, relative_path: str) -> Path:
    """解析图片的绝对路径，并确保结果位于配置的图片根目录内。"""

    root = image_dir.resolve()
    candidate = (root / validate_relative_path(relative_path)).resolve()
    if not candidate.is_relative_to(root):
        raise ImageValidationError("图片路径越出图片根目录，已拒绝访问。")
    return candidate


def save_prepared_image(image_dir: Path, relative_path: str, prepared: PreparedImage) -> Path:
    """原子写入图片文件并返回绝对路径；文件名由系统生成，不使用用户输入。"""

    target = resolve_image_path(image_dir, relative_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "wb") as handle:
            handle.write(prepared.data)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists():
            raise ImageValidationError("图片目标路径已存在，为避免覆盖历史文件已中止保存。")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)
    return target


def load_image(image_dir: Path, relative_path: str) -> Image.Image:
    """读取本地图片为 RGB 图像，供界面展示或叠加检测框。"""

    path = resolve_image_path(image_dir, relative_path)
    if not path.is_file():
        raise ImageValidationError("原始证据图片文件缺失，无法展示；数据库记录仍然保留。")
    try:
        with Image.open(path) as opened:
            opened.load()
            return _to_rgb(opened)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("原始证据图片文件损坏，无法展示；数据库记录仍然保留。") from exc


@lru_cache(maxsize=16)
def _load_label_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """优先使用可渲染中文的系统字体；找不到时退回 Pillow 默认字体。"""

    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/msyhbd.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), font_size)
            except OSError:
                continue
    return ImageFont.load_default()


@dataclass(frozen=True)
class BoxAnnotation:
    """叠加在原始照片上的一个只读标注。"""

    bounding_box: tuple[float, float, float, float]
    label: str
    color: str = "#1D4ED8"


def render_annotations(image: Image.Image, annotations: Sequence[BoxAnnotation]) -> Image.Image:
    """在图片副本上绘制检测框；不会修改原始证据文件。

    坐标始终是归一化画面坐标，仅用于可视化定位，不代表真实世界三维位置。
    """

    canvas = _to_rgb(image).copy()
    if not annotations:
        return canvas
    width, height = canvas.size
    draw = ImageDraw.Draw(canvas)
    stroke = max(2, int(round(min(width, height) * 0.004)))
    font_size = max(14, int(round(min(width, height) * 0.022)))
    font = _load_label_font(font_size)

    for annotation in annotations:
        x_min, y_min, x_max, y_max = annotation.bounding_box
        left = int(round(max(0.0, min(1.0, x_min)) * width))
        top = int(round(max(0.0, min(1.0, y_min)) * height))
        right = int(round(max(0.0, min(1.0, x_max)) * width))
        bottom = int(round(max(0.0, min(1.0, y_max)) * height))
        draw.rectangle(
            [left, top, max(left + 1, right), max(top + 1, bottom)],
            outline=annotation.color,
            width=stroke,
        )
        text = annotation.label
        if not text:
            continue
        try:
            text_box = draw.textbbox((0, 0), text, font=font)
        except UnicodeEncodeError:
            text = text.encode("ascii", "replace").decode("ascii")
            text_box = draw.textbbox((0, 0), text, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        label_left = min(max(0, left), max(0, width - text_width - 8))
        label_top = top - text_height - 8
        if label_top < 0:
            label_top = min(max(0, top + 2), max(0, height - text_height - 6))
        draw.rectangle(
            [label_left, label_top, label_left + text_width + 8, label_top + text_height + 6],
            fill=annotation.color,
        )
        draw.text(
            (label_left + 4, label_top + 2 - text_box[1]),
            text,
            font=font,
            fill="#FFFFFF",
        )
    return canvas
