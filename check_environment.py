"""检查 ChronoSpace 视觉实验环境（显卡、CUDA 版 PyTorch、依赖与本地模型）。

用法（必须使用独立视觉环境）：
    .\.venv-vision\Scripts\python.exe check_environment.py
    .\.venv-vision\Scripts\python.exe check_environment.py --strict-gpu

退出码：0 表示就绪；1 表示依赖或 CUDA 检查失败；3 表示依赖正常但本地模型不完整。
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chronospace.vision.runtime import (  # noqa: E402
    MANIFEST_FILENAME,
    MODEL_REQUIRED_FILES,
    MODEL_REVISION,
    missing_model_files,
    package_version,
    read_manifest,
    resolve_model_dir,
)
from chronospace.vision.sam_runtime import (  # noqa: E402
    SAM_MANIFEST_FILENAME,
    SAM_REQUIRED_FILES,
    SAM_REVISION,
    missing_sam_model_files,
    read_sam_manifest,
    resolve_sam_model_dir,
)

_DISTRIBUTIONS: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("transformers", "transformers"),
    ("tokenizers", "tokenizers"),
    ("safetensors", "safetensors"),
    ("huggingface-hub", "huggingface_hub"),
    ("numpy", "numpy"),
    ("Pillow", "PIL"),
    ("pydantic", "pydantic"),
    ("streamlit", "streamlit"),
    ("pandas", "pandas"),
)


def _check_nvidia_smi() -> dict[str, Any]:
    """读取驱动报告的 GPU 信息；没有 nvidia-smi 不视为依赖失败（CPU 模式可用）。"""

    executable = shutil.which("nvidia-smi")
    info: dict[str, Any] = {"found": bool(executable), "path": executable}
    if not executable:
        return info
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        info["returncode"] = completed.returncode
        info["stdout"] = completed.stdout.strip()
        info["stderr"] = completed.stderr.strip()[:500]
        if completed.returncode != 0:
            info["error"] = completed.stderr.strip()[:300] or "nvidia-smi 返回非零退出码"
    except (OSError, subprocess.SubprocessError) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _gib(value_bytes: int | float) -> float:
    return round(float(value_bytes) / (1024**3), 2)


def _mib(value_bytes: int | float) -> float:
    return round(float(value_bytes) / (1024**2), 1)


def _check_torch() -> tuple[dict[str, Any], bool]:
    """导入 PyTorch，检查 CUDA 可用性并运行一次真实矩阵乘法内核。"""

    report: dict[str, Any] = {"installed": False, "cuda_available": False, "smoke": {"passed": False}}
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:
        report["import_error"] = f"{type(exc).__name__}: {exc}"
        return report, False

    report["installed"] = True
    report["version"] = torch.__version__
    report["torch_cuda_build"] = torch.version.cuda
    report["cudnn_version"] = torch.backends.cudnn.version()
    report["cuda_available"] = bool(torch.cuda.is_available())
    if not report["cuda_available"]:
        report["mode"] = "cpu-fallback"
        return report, False

    try:
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        capability = f"{props.major}.{props.minor}"
        arch_list = list(torch.cuda.get_arch_list())
        compiled_arch = f"sm_{props.major}{props.minor}"
        report["device_index"] = index
        report["device_name"] = props.name
        report["compute_capability"] = capability
        report["total_memory_bytes"] = int(total_bytes)
        report["total_memory_gib"] = _gib(total_bytes)
        report["free_memory_bytes"] = int(free_bytes)
        report["free_memory_gib"] = _gib(free_bytes)
        report["arch_list"] = arch_list
        report["compiled_for_device_arch"] = compiled_arch in arch_list
        report["mode"] = "gpu"
    except Exception as exc:
        report["error"] = f"读取 CUDA 设备信息失败：{type(exc).__name__}: {exc}"
        return report, False

    # 真正启动一个 CUDA 内核并同步，确认 PyTorch 能在这块 GPU（含 sm_120）上计算。
    try:
        with torch.inference_mode():
            left = torch.ones((256, 256), dtype=torch.float32, device="cuda")
            result = left @ left
            torch.cuda.synchronize()
            value = float(result[0, 0].item())
        passed = abs(value - 256.0) < 1e-3
        report["smoke"] = {"passed": passed, "operation": "256x256 ones matmul", "value": value}
        if passed:
            report["smoke_peak_allocated_mib"] = _mib(torch.cuda.max_memory_allocated())
        else:
            report["error"] = "CUDA 矩阵乘法结果不正确"
    except Exception as exc:
        report["smoke"]["error"] = f"{type(exc).__name__}: {exc}"
        report["error"] = f"CUDA 内核执行失败：{type(exc).__name__}: {exc}"
    return report, bool(report["smoke"]["passed"])


def collect_report(model_dir: Path, sam_model_dir: Path | None = None) -> dict[str, Any]:
    """收集检查结果，供终端展示与可选 JSON 输出。"""

    packages: dict[str, Any] = {}
    deps_ok = True
    for distribution, module_name in _DISTRIBUTIONS:
        version = package_version(distribution)
        importable = False
        import_error: str | None = None
        if version is not None:
            try:
                importlib.import_module(module_name)
                importable = True
            except Exception as exc:  # pragma: no cover - 诊断用
                import_error = f"{type(exc).__name__}: {exc}"
        packages[distribution] = {"version": version, "importable": importable, "import_error": import_error}
        if version is None or not importable:
            deps_ok = False

    torch_report, cuda_ok = _check_torch()
    if not torch_report.get("installed"):
        deps_ok = False

    missing = missing_model_files(model_dir)
    manifest = read_manifest(model_dir)
    model_size_bytes = 0
    present_files: list[str] = []
    for path in model_dir.glob("*"):
        if path.is_file() and path.name != MANIFEST_FILENAME:
            present_files.append(path.name)
            model_size_bytes += path.stat().st_size
    model_ok = not missing
    revision_matches = bool(manifest and manifest.get("revision") == MODEL_REVISION)

    sam_dir = sam_model_dir or resolve_sam_model_dir()
    sam_missing = missing_sam_model_files(sam_dir)
    sam_manifest = read_sam_manifest(sam_dir)
    sam_size_bytes = 0
    sam_present_files: list[str] = []
    for path in sam_dir.glob("*"):
        if path.is_file() and path.name != SAM_MANIFEST_FILENAME:
            sam_present_files.append(path.name)
            sam_size_bytes += path.stat().st_size
    sam_revision_matches = bool(sam_manifest and sam_manifest.get("revision") == SAM_REVISION)

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "is_vision_venv": Path(sys.executable).resolve().is_relative_to(
                (PROJECT_ROOT / ".venv-vision").resolve()
            ),
        },
        "packages": packages,
        "dependencies_ok": deps_ok,
        "nvidia_smi": _check_nvidia_smi(),
        "torch": torch_report,
        "cuda_usable": cuda_ok,
        "model": {
            "dir": str(model_dir),
            "required_files": list(MODEL_REQUIRED_FILES),
            "present_files": sorted(present_files),
            "missing_files": missing,
            "complete": model_ok,
            "size_mib": round(model_size_bytes / (1024**2), 1),
            "manifest_found": manifest is not None,
            "manifest_repo_id": manifest.get("repo_id") if manifest else None,
            "manifest_revision": manifest.get("revision") if manifest else None,
            "revision_matches": revision_matches,
            "pinned_revision": MODEL_REVISION,
        },
        "sam_model": {
            "dir": str(sam_dir),
            "required_files": list(SAM_REQUIRED_FILES),
            "present_files": sorted(sam_present_files),
            "missing_files": sam_missing,
            "complete": not sam_missing,
            "size_mib": round(sam_size_bytes / (1024**2), 1),
            "manifest_found": sam_manifest is not None,
            "manifest_repo_id": sam_manifest.get("repo_id") if sam_manifest else None,
            "manifest_revision": sam_manifest.get("revision") if sam_manifest else None,
            "license": sam_manifest.get("license") if sam_manifest else None,
            "revision_matches": sam_revision_matches,
            "pinned_revision": SAM_REVISION,
        },
        "offline_environment": {
            name: os.environ.get(name)
            for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
        },
    }


def print_report(report: dict[str, Any], *, strict_gpu: bool) -> None:
    print("=" * 68)
    print("溯界 ChronoSpace · 视觉实验环境体检")
    print("=" * 68)
    python_info = report["python"]
    location = "独立视觉环境 .venv-vision" if python_info["is_vision_venv"] else "非 .venv-vision 解释器"
    print(f"[Python] {python_info['version']} | {location}")
    print(f"         {python_info['executable']}")

    print("\n[依赖包]")
    for name, info in report["packages"].items():
        if info["version"] is None:
            print(f"  [缺失] {name}")
        elif not info["importable"]:
            print(f"  [失败] {name} {info['version']} 导入失败：{info['import_error']}")
        else:
            print(f"  [正常] {name} {info['version']}")
    if not report["dependencies_ok"]:
        print("  提示：请在项目根目录运行 setup_vision.ps1，或使用 .venv-vision\\Scripts\\python.exe 运行本脚本。")

    print("\n[显卡驱动]")
    smi = report["nvidia_smi"]
    if not smi.get("found"):
        print("  未发现 nvidia-smi（没有 NVIDIA GPU 或驱动不在 PATH）；CPU 备用模式仍可使用。")
    elif smi.get("returncode") == 0:
        for line in smi.get("stdout", "").splitlines():
            print(f"  GPU: {line}  (name, total MiB, free MiB, driver)")
    else:
        print(f"  nvidia-smi 调用异常：{smi.get('error') or smi.get('stderr')}")

    print("\n[PyTorch / CUDA]")
    torch_info = report["torch"]
    if not torch_info.get("installed"):
        print(f"  PyTorch 不可用：{torch_info.get('import_error', '未安装')}")
    else:
        print(
            f"  torch {torch_info.get('version')} | torch.version.cuda={torch_info.get('torch_cuda_build')} "
            f"| cuDNN={torch_info.get('cudnn_version')}"
        )
        if torch_info.get("cuda_available"):
            print(
                f"  GPU: {torch_info.get('device_name')} | 计算能力 {torch_info.get('compute_capability')} "
                f"| 显存 {torch_info.get('free_memory_gib')}/{torch_info.get('total_memory_gib')} GiB 可用/总计"
            )
            print(
                f"  编译架构匹配：{'是' if torch_info.get('compiled_for_device_arch') else '否（以实际内核测试为准）'} "
                f"| arch_list={torch_info.get('arch_list')}"
            )
            smoke = torch_info.get("smoke", {})
            if smoke.get("passed"):
                print(f"  [通过] CUDA 实际计算测试：矩阵乘法结果 {smoke.get('value')}，可执行 GPU 推理。")
            else:
                print(f"  [失败] CUDA 计算测试：{smoke.get('error', torch_info.get('error', '未知错误'))}")
                print("         推理脚本在 --device auto 下仍可回退 CPU（--device cpu）。")
        else:
            print("  CUDA 不可用：--device auto 将使用 CPU 备用模式（或当前为 CPU 版 PyTorch）。")
            if torch_info.get("error"):
                print(f"  CUDA 错误：{torch_info['error']}")
    if strict_gpu and not report["cuda_usable"]:
        print("  [--strict-gpu] 要求 GPU 可用且 CUDA 实际计算通过，本项不满足。")

    print("\n[本地模型]")
    model = report["model"]
    print(f"  目录：{model['dir']}")
    print(f"  文件：{len(model['present_files'])} 个，非清单文件合计 {model['size_mib']} MiB")
    if model["complete"]:
        print("  [正常] 必需模型文件齐全，可离线加载。")
    else:
        print(f"  [缺失] {', '.join(model['missing_files'])}；请运行 setup_vision.ps1 或 scripts/download_vision_model.py。")
    if model["manifest_found"]:
        print(f"  下载清单：{model['manifest_repo_id']} @ {model['manifest_revision']}")
        if not model["revision_matches"]:
            print(f"  [警告] 清单提交与脚本固定提交不一致（脚本固定 {model['pinned_revision']}）。")
    else:
        print("  下载清单：未找到（文件齐全仍可加载，但无法核对版本与校验和）。")

    print("\n[本地分割模型 SAM 2.1 Tiny]")
    sam = report["sam_model"]
    print(f"  目录：{sam['dir']}")
    print(f"  文件：{len(sam['present_files'])} 个，非清单文件合计 {sam['size_mib']} MiB")
    if sam["complete"]:
        print(f"  [正常] 必需模型文件齐全，可离线加载；许可证 {sam.get('license') or '见清单'}。")
    else:
        print(f"  [缺失] {', '.join(sam['missing_files'])}；请运行 setup_vision.ps1 或 scripts/download_sam_model.py。")
    if sam["manifest_found"]:
        print(f"  下载清单：{sam['manifest_repo_id']} @ {sam['manifest_revision']}")
        if not sam["revision_matches"]:
            print(f"  [警告] 清单提交与脚本固定提交不一致（脚本固定 {sam['pinned_revision']}）。")
    else:
        print("  下载清单：未找到（文件齐全仍可加载，但无法核对版本与校验和）。")

    print("\n" + "-" * 68)
    if not report["dependencies_ok"]:
        print("结论：环境未就绪（依赖缺失或导入失败）。")
    elif strict_gpu and not report["cuda_usable"]:
        print("结论：环境未满足 --strict-gpu（无法使用 CUDA）；CPU 备用模式可用。")
    elif not model["complete"] or not sam["complete"]:
        print("结论：依赖正常，但本地检测/分割模型不完整，尚不能完整离线推理。")
    else:
        mode = "GPU（CUDA 可用）" if report["cuda_usable"] else "CPU 备用模式"
        print(f"结论：环境就绪，推理模式为 {mode}。")
    print("下一步示例：")
    print("  .\\.venv-vision\\Scripts\\python.exe test_inference.py path\\to\\photo.jpg --device auto")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查 ChronoSpace 视觉实验环境")
    parser.add_argument("--strict-gpu", action="store_true", help="要求 GPU 可用且 CUDA 计算通过，否则返回非零")
    parser.add_argument("--model-dir", default=None, help="本地模型目录（默认 models/grounding-dino-tiny）")
    parser.add_argument("--sam-model-dir", default=None, help="本地 SAM 模型目录（默认 models/sam2.1-hiera-tiny）")
    parser.add_argument("--json", action="store_true", help="同时输出完整 JSON 报告")
    args = parser.parse_args(argv)
    model_dir = resolve_model_dir(args.model_dir)
    sam_model_dir = resolve_sam_model_dir(args.sam_model_dir)
    report = collect_report(model_dir, sam_model_dir)
    print_report(report, strict_gpu=args.strict_gpu)
    if args.json:
        print("\nJSON:")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["dependencies_ok"] or (args.strict_gpu and not report["cuda_usable"]):
        return 1
    if not report["model"]["complete"] or not report["sam_model"]["complete"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
