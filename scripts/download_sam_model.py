"""下载公开预训练模型 facebook/sam2.1-hiera-tiny 到本地并生成 SHA-256 清单。

只下载模型文件，不包含/不上传任何用户照片；固定到经验证的 Hugging Face commit。
推理阶段始终只读本地目录，不访问网络。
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

from chronospace.vision.runtime import sha256_file  # noqa: E402
from chronospace.vision.sam_runtime import (  # noqa: E402
    SAM_ALLOW_PATTERNS,
    SAM_LICENSE,
    SAM_MANIFEST_FILENAME,
    SAM_REPO_ID,
    SAM_REQUIRED_FILES,
    SAM_REVISION,
    missing_sam_model_files,
    read_sam_manifest,
    resolve_sam_model_dir,
)


def _write_manifest(model_dir: Path) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    total = 0
    for filename in SAM_ALLOW_PATTERNS:
        path = model_dir / filename
        if not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        print(f"  计算校验和 {filename} ({size / (1024 * 1024):.1f} MiB)...", flush=True)
        files[filename] = {"size_bytes": size, "sha256": sha256_file(path)}
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "repo_id": SAM_REPO_ID,
        "revision": SAM_REVISION,
        "license": SAM_LICENSE,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": f"https://huggingface.co/{SAM_REPO_ID}/tree/{SAM_REVISION}",
        "files": files,
        "total_bytes": total,
    }
    target = model_dir / SAM_MANIFEST_FILENAME
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, target)
    return manifest


def download_sam_model(output_dir: Path, *, refresh_manifest: bool = False) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = read_sam_manifest(output_dir)
    if (
        not missing_sam_model_files(output_dir)
        and existing is not None
        and existing.get("repo_id") == SAM_REPO_ID
        and existing.get("revision") == SAM_REVISION
    ):
        if refresh_manifest:
            print(f"本地 SAM 模型完整，仅刷新校验清单：{output_dir}")
            return _write_manifest(output_dir)
        print(f"本地 SAM 模型已完整，跳过下载：{output_dir}")
        return existing

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("缺少 huggingface_hub；请先运行 setup_vision.ps1 安装视觉环境依赖。") from exc

    print(f"SAM 模型仓库：{SAM_REPO_ID}")
    print(f"固定提交：{SAM_REVISION}")
    print(f"下载目录：{output_dir}")
    print("仅下载公开模型文件；不上传任何本地照片。", flush=True)
    try:
        snapshot_download(
            repo_id=SAM_REPO_ID,
            revision=SAM_REVISION,
            local_dir=str(output_dir),
            allow_patterns=list(SAM_ALLOW_PATTERNS),
        )
    except Exception as exc:
        print(f"SAM 模型下载失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        print("请检查网络/代理或 Hugging Face 可访问性后重新运行 setup_vision.ps1 或本脚本。", file=sys.stderr)
        raise SystemExit(1) from exc
    missing = missing_sam_model_files(output_dir)
    if missing:
        print(f"下载后仍缺少必要文件：{', '.join(missing)}", file=sys.stderr)
        raise SystemExit(1)
    manifest = _write_manifest(output_dir)
    print(
        f"SAM 模型下载完成：{len(manifest['files'])} 个文件，"
        f"{manifest['total_bytes'] / (1024 * 1024):.1f} MiB（含 README 等非权重文件）。"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载 SAM 2.1 Tiny 到本地模型目录")
    parser.add_argument("--output-dir", default=None, help="默认 models/sam2.1-hiera-tiny，可用 CHRONOSPACE_SAM_MODEL_DIR")
    parser.add_argument("--check-only", action="store_true", help="只检查本地模型是否完整，不联网")
    parser.add_argument("--refresh-manifest", action="store_true", help="本地完整时离线重算 SHA-256 清单")
    args = parser.parse_args(argv)
    output_dir = resolve_sam_model_dir(args.output_dir)
    if args.check_only:
        missing = missing_sam_model_files(output_dir)
        manifest = read_sam_manifest(output_dir)
        print(f"SAM 模型目录：{output_dir}")
        if missing:
            print(f"SAM 模型不完整，缺少：{', '.join(missing)}")
            return 1
        print("SAM 模型文件完整。")
        if manifest:
            print(f"清单记录：{manifest.get('repo_id')} @ {manifest.get('revision')}，许可证 {manifest.get('license')}")
        return 0
    try:
        download_sam_model(output_dir, refresh_manifest=args.refresh_manifest)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
