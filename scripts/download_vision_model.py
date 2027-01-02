"""下载 Grounding DINO Tiny 到本地模型目录并生成校验清单。

此脚本只下载公开的预训练模型文件（不包含任何用户照片），下载完成后推理脚本
只读取本地目录，不再访问网络。

用法：
    .\.venv-vision\Scripts\python.exe scripts\download_vision_model.py
    .\.venv-vision\Scripts\python.exe scripts\download_vision_model.py --check-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chronospace.vision.runtime import (  # noqa: E402
    MANIFEST_FILENAME,
    MODEL_ALLOW_PATTERNS,
    MODEL_LICENSE,
    MODEL_REPO_ID,
    MODEL_REQUIRED_FILES,
    MODEL_REVISION,
    missing_model_files,
    read_manifest,
    resolve_model_dir,
    sha256_file,
)


def _write_manifest(model_dir: Path, repo_id: str, revision: str) -> dict[str, Any]:
    """为已下载的模型文件生成带大小与 SHA-256 的本地清单。"""

    files: dict[str, dict[str, Any]] = {}
    total = 0
    for filename in MODEL_ALLOW_PATTERNS:
        path = model_dir / filename
        if not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        print(f"  计算校验和 {filename} ({size / (1024 * 1024):.1f} MiB)...", flush=True)
        files[filename] = {"size_bytes": size, "sha256": sha256_file(path)}
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "repo_id": repo_id,
        "revision": revision,
        "license": MODEL_LICENSE,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": f"https://huggingface.co/{repo_id}/tree/{revision}",
        "files": files,
        "total_bytes": total,
    }
    target = model_dir / MANIFEST_FILENAME
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, target)
    return manifest


def download_model(
    output_dir: Path,
    *,
    repo_id: str = MODEL_REPO_ID,
    revision: str = MODEL_REVISION,
    force_refresh_manifest: bool = False,
) -> dict[str, Any]:
    """下载模型文件并返回清单。

    如果目录已完整且清单记录的正是同一仓库/提交，直接复用本地文件，不访问网络。
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(output_dir)
    if (
        not missing_model_files(output_dir)
        and manifest is not None
        and manifest.get("repo_id") == repo_id
        and manifest.get("revision") == revision
    ):
        if force_refresh_manifest:
            print(f"本地模型已完整，不联网，仅重新生成校验清单：{output_dir}")
            return _write_manifest(output_dir, repo_id, revision)
        print(f"本地模型已完整，跳过下载：{output_dir}")
        return manifest

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - 由 setup_vision.ps1 预防
        raise SystemExit(
            "缺少 huggingface_hub。请先运行 setup_vision.ps1，或在视觉环境中执行 "
            "pip install -r requirements-vision.txt"
        ) from exc

    print(f"模型仓库：{repo_id}")
    print(f"固定提交：{revision}")
    print(f"下载目录：{output_dir}")
    print("仅下载模型文件；不上传任何本地照片。", flush=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(output_dir),
            allow_patterns=list(MODEL_ALLOW_PATTERNS),
        )
    except Exception as exc:
        print(f"模型下载失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "请检查网络/代理或 Hugging Face 可访问性后重新运行。已下载的完整文件会自动复用；"
            "也可以手动设置 HF_ENDPOINT 镜像后重试。",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    missing = missing_model_files(output_dir)
    if missing:
        print(f"下载后仍缺少必要文件：{', '.join(missing)}", file=sys.stderr)
        raise SystemExit(1)
    manifest = _write_manifest(output_dir, repo_id, revision)
    print(
        f"模型下载完成：{len(manifest['files'])} 个文件，"
        f"{manifest['total_bytes'] / (1024 * 1024):.1f} MiB（含非权重文件）"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载 Grounding DINO Tiny 到本地模型目录")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="模型保存目录（默认 models/grounding-dino-tiny，也可用 CHRONOSPACE_VISION_MODEL_DIR）",
    )
    parser.add_argument("--repo-id", default=MODEL_REPO_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只检查本地模型文件是否完整，不联网下载",
    )
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="本地文件已完整时仍重新计算并写入校验清单",
    )
    args = parser.parse_args(argv)
    output_dir = resolve_model_dir(args.output_dir)
    if args.check_only:
        missing = missing_model_files(output_dir)
        manifest = read_manifest(output_dir)
        print(f"模型目录：{output_dir}")
        if missing:
            print(f"模型不完整，缺少：{', '.join(missing)}")
            return 1
        print("模型文件完整。")
        if manifest:
            print(f"清单记录：{manifest.get('repo_id')} @ {manifest.get('revision')}")
            print(f"文件数：{len(manifest.get('files', {}))}；总大小：{manifest.get('total_bytes')} bytes")
        else:
            print("提示：还没有校验清单 chronospace_manifest.json。")
        return 0
    try:
        download_model(
            output_dir,
            repo_id=args.repo_id,
            revision=args.revision,
            force_refresh_manifest=args.refresh_manifest,
        )
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
