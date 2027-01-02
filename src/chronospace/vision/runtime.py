"""视觉实验的路径、模型清单与环境元数据辅助（不导入 torch / transformers）。"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_VISION_VENV: Path = PROJECT_ROOT / ".venv-vision"
DEFAULT_MODEL_DIR: Path = PROJECT_ROOT / "models" / "grounding-dino-tiny"
DEFAULT_OUTPUT_DIR: Path = PROJECT_ROOT / "experiments" / "results" / "vision"

MODEL_REPO_ID: str = "IDEA-Research/grounding-dino-tiny"
# 2024-05-12 的固定提交；下载与加载都使用这一提交，避免上游后续变化导致不可复现。
MODEL_REVISION: str = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
MODEL_LICENSE: str = "Apache-2.0"
MANIFEST_FILENAME: str = "chronospace_manifest.json"

# 不下载 pytorch_model.bin（与 safetensors 权重重复），只保留 Transformers 推理所需文件。
MODEL_ALLOW_PATTERNS: tuple[str, ...] = (
    "README.md",
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
MODEL_REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
MODEL_OPTIONAL_FILES: tuple[str, ...] = (
    "README.md",
    "added_tokens.json",
    "special_tokens_map.json",
    "vocab.txt",
)


def resolve_model_dir(value: str | os.PathLike[str] | None = None) -> Path:
    """解析本地模型目录：显式参数 > ``CHRONOSPACE_VISION_MODEL_DIR`` > 项目默认。"""

    if value is not None and str(value).strip():
        return Path(value).expanduser().resolve()
    from_env = os.environ.get("CHRONOSPACE_VISION_MODEL_DIR", "").strip()
    if from_env:
        return Path(from_env).expanduser().resolve()
    return DEFAULT_MODEL_DIR


def resolve_output_dir(value: str | os.PathLike[str] | None = None) -> Path:
    """解析推理输出根目录；默认落在被 .gitignore 忽略的实验结果目录。"""

    if value is not None and str(value).strip():
        return Path(value).expanduser().resolve()
    from_env = os.environ.get("CHRONOSPACE_VISION_OUTPUT_DIR", "").strip()
    if from_env:
        return Path(from_env).expanduser().resolve()
    return DEFAULT_OUTPUT_DIR


def missing_model_files(model_dir: Path) -> list[str]:
    """返回缺失或为空的必需模型文件；空列表表示本地权重文件齐全。"""

    missing: list[str] = []
    for filename in MODEL_REQUIRED_FILES:
        candidate = model_dir / filename
        if not candidate.is_file() or candidate.stat().st_size <= 0:
            missing.append(filename)
    return missing


def read_manifest(model_dir: Path) -> dict[str, Any] | None:
    """读取下载清单；文件不存在或损坏时返回 ``None``。"""

    path = model_dir / MANIFEST_FILENAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """流式计算文件 SHA-256，避免把大权重一次性读入内存。"""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def package_version(distribution: str) -> str | None:
    """读取已安装包的版本；未安装返回 ``None``。"""

    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def base_runtime_metadata() -> dict[str, Any]:
    """不加载模型即可收集的最小运行环境元数据。"""

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": {
            name: package_version(name)
            for name in (
                "torch",
                "torchvision",
                "transformers",
                "tokenizers",
                "safetensors",
                "huggingface-hub",
                "numpy",
                "Pillow",
                "pydantic",
            )
        },
        "model": {
            "repo_id": MODEL_REPO_ID,
            "revision": MODEL_REVISION,
            "license": MODEL_LICENSE,
            "local_dir": str(DEFAULT_MODEL_DIR),
        },
        "offline_environment": {
            name: os.environ.get(name)
            for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
        },
        "model_manifest": read_manifest(DEFAULT_MODEL_DIR),
    }
