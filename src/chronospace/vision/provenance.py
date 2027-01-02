"""图片数据性质判定：合成演示图片不得被标记为真实数据。

判定依据（满足任一即视为演示图片）：
1. 图片路径位于 ``data/samples/``、``data/images/demo/`` 等项目演示目录下；
2. 图片文件内容的 SHA-256 与 ``data/samples/images/`` 中的合成演示图一致
   （即使被复制到其他目录或重命名，仍识别为演示图片）。

该模块只读本地文件，不访问网络，也不修改图片。
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# 仓库存量合成演示图片的已知哈希（Task 001/002）；动态扫描作为补充。
_KNOWN_DEMO_SHA256 = frozenset(
    {
        "f4ea61c60da1cb009227c816f7670c021d51ef00aae60e28bad603a0c430d82c",
        "98792782d85c0c4f311631da0e0fdd244d43b6ef9c5ead6f7de034df8b585df7",
        "74eab779304285df76271858d8760f5ca5e175df9d069f2532d5386d503060b4",
        "fe5f7661078ef43716bc0933eaf0bf9e4aee2f85d771f98c1d70fa25d54f94f4",
    }
)

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=8)
def _demo_image_hashes_for_root(root_text: str) -> frozenset[str]:
    root = Path(root_text)
    hashes = set(_KNOWN_DEMO_SHA256)
    image_dir = root / "data" / "samples" / "images"
    if image_dir.is_dir():
        for path in image_dir.iterdir():
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES:
                try:
                    hashes.add(sha256_file(path))
                except OSError:
                    continue
    return frozenset(hashes)


def demo_image_hashes(project_root: str | Path | None = None) -> frozenset[str]:
    root = PROJECT_ROOT if project_root is None else Path(project_root)
    return _demo_image_hashes_for_root(str(root.resolve()))


def _is_under_demo_directory(path: Path, project_root: Path) -> bool:
    try:
        relative = path.resolve().relative_to(project_root.resolve())
    except ValueError:
        return False
    posix = relative.as_posix().casefold()
    if posix.startswith("data/samples/"):
        return True
    if posix.startswith("data/images/demo/"):
        return True
    return False


def is_demo_image_path(
    path: str | Path,
    *,
    image_sha256: str | None = None,
    project_root: str | Path | None = None,
) -> bool:
    """返回该本地图片是否属于合成演示数据（路径或内容哈希任一命中）。"""

    root = PROJECT_ROOT if project_root is None else Path(project_root)
    image_path = Path(path)
    if _is_under_demo_directory(image_path, root):
        return True
    digest = (image_sha256 or "").lower() or sha256_file(image_path)
    return digest in demo_image_hashes(root)
