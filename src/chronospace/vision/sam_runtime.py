"""Task 004：SAM 2.1 Tiny 本地运行时路径、固定版本与校验清单（纯 stdlib）。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from chronospace.vision.runtime import PROJECT_ROOT, sha256_file

DEFAULT_SAM_MODEL_DIR = PROJECT_ROOT / "models" / "sam2.1-hiera-tiny"
SAM_REPO_ID = "facebook/sam2.1-hiera-tiny"
SAM_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
SAM_LICENSE = "Apache-2.0"
SAM_MANIFEST_FILENAME = "chronospace_manifest_sam2.json"
SAM_ALLOW_PATTERNS = (
    "README.md",
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "model.safetensors",
)
SAM_REQUIRED_FILES = (
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "model.safetensors",
)


def resolve_sam_model_dir(value: str | os.PathLike[str] | None = None) -> Path:
    if value is not None and str(value).strip():
        return Path(value).expanduser().resolve()
    env_value = os.environ.get("CHRONOSPACE_SAM_MODEL_DIR", "").strip()
    if env_value:
        return Path(env_value).expanduser().resolve()
    return DEFAULT_SAM_MODEL_DIR.resolve()


def missing_sam_model_files(model_dir: str | os.PathLike[str] | None = None) -> list[str]:
    root = resolve_sam_model_dir(model_dir)
    return [name for name in SAM_REQUIRED_FILES if not (root / name).is_file()]


def read_sam_manifest(model_dir: str | os.PathLike[str] | None = None) -> dict[str, Any] | None:
    target = resolve_sam_model_dir(model_dir) / SAM_MANIFEST_FILENAME
    if not target.is_file():
        return None
    try:
        value = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def sam_model_files_summary(model_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    root = resolve_sam_model_dir(model_dir)
    files: dict[str, dict[str, Any]] = {}
    total = 0
    for name in SAM_ALLOW_PATTERNS:
        path = root / name
        if path.is_file():
            size = path.stat().st_size
            total += size
            files[name] = {"size_bytes": size}
    return {"total_bytes": total, "files": files}
