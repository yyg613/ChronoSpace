"""Grounding DINO Tiny 单张图片本地推理测试（GPU 优先，CPU 备用）。

示例：
    .\.venv-vision\Scripts\python.exe test_inference.py data\images\real\photo.jpg
    .\.venv-vision\Scripts\python.exe test_inference.py photo.jpg --device cpu --repeat 1

每次运行会在 experiments/results/vision/<时间戳_图片名>/ 下写出：
- detections.json：可直接被现有 ChronoSpace 观测 JSON 校验器读取的检测结果；
- annotated.png：带检测框与中文标签的本地预览图；
- metrics.json：耗时、峰值显存、设备、阈值、模型版本与诊断信息。

本脚本强制离线加载本地模型（HF_HUB_OFFLINE=1 且 local_files_only=True），不会上传图片。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

# 必须在导入 transformers / detector 之前设置：推理阶段绝不访问模型中心。
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

from chronospace.utils.image_utils import (  # noqa: E402
    BoxAnnotation,
    render_annotations,
)
from chronospace.vision.runtime import (  # noqa: E402
    MODEL_REPO_ID,
    package_version,
    read_manifest,
    resolve_model_dir,
    resolve_output_dir,
)
from chronospace.vision.provenance import is_demo_image_path  # noqa: E402
from chronospace.vision.taxonomy import TARGET_CLASSES  # noqa: E402

_COLORS_BY_CATEGORY = {target.category: target.color for target in TARGET_CLASSES}


def _mib(value_bytes: int | float | None) -> float | None:
    if value_bytes is None:
        return None
    return round(float(value_bytes) / (1024**2), 3)


def _load_rgb_image(path: Path) -> Image.Image:
    """读取并应用 EXIF 方向、转换为 RGB；输入只在本机内存中处理。"""

    if not path.is_file():
        raise FileNotFoundError(f"找不到输入图片：{path}")
    try:
        with Image.open(path) as opened:
            oriented = ImageOps.exif_transpose(opened)
            oriented.load()
            return oriented.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"无法读取图片 {path.name}：{type(exc).__name__}: {exc}") from exc


def _timed_detection(detector: Any, image: Image.Image) -> tuple[Any, float]:
    """执行一次端到端检测（预处理 + 前向 + 后处理）并返回毫秒耗时。"""

    import torch  # 仅视觉环境安装

    is_cuda = str(detector.device).startswith("cuda")
    if is_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    outcome = detector.detect_image(image)
    if is_cuda:
        # 确保 GPU 上所有异步内核完成后再停止计时。
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return outcome, elapsed_ms


def _timing_summary(values: list[float]) -> dict[str, Any]:
    return {
        "runs_ms": [round(value, 3) for value in values],
        "mean_ms": round(statistics.mean(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
        "stdev_ms": round(statistics.stdev(values), 3) if len(values) > 1 else None,
    }


def _make_run_dir(output_root: Path, input_path: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", input_path.stem).strip("_")[:36] or "image"
    run_dir = output_root / f"{stamp}_{stem}"
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def _cuda_device_details(torch_module: Any, device: str) -> dict[str, Any]:
    details: dict[str, Any] = {
        "type": "cuda" if device.startswith("cuda") else "cpu",
        "torch_device": device,
        "name": platform.processor() or platform.machine(),
        "compute_capability": None,
        "torch_version": torch_module.__version__,
        "torch_cuda_build": torch_module.version.cuda,
    }
    if device.startswith("cuda"):
        index = torch_module.device(device).index
        if index is None:
            index = torch_module.cuda.current_device()
        props = torch_module.cuda.get_device_properties(index)
        details.update(
            {
                "index": index,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_mib": _mib(props.total_memory),
                "architecture_list": list(torch_module.cuda.get_arch_list()),
            }
        )
    return details


def run_inference(args: argparse.Namespace) -> int:
    try:
        import torch  # noqa: F401
        from chronospace.vision.detector import GroundingDinoDetector
    except ImportError as exc:
        print(
            "当前 Python 环境没有安装视觉依赖 "
            f"({type(exc).__name__}: {exc})。\n"
            "请使用独立视觉环境运行：.\\\\.venv-vision\\\\Scripts\\\\python.exe test_inference.py ...，"
            "或先执行 setup_vision.ps1。",
            file=sys.stderr,
        )
        return 1

    input_path = Path(args.image).expanduser().resolve()
    image = _load_rgb_image(input_path)
    image_is_demo = is_demo_image_path(input_path)
    model_dir = resolve_model_dir(args.model_dir)
    if args.warmup < 0:
        raise ValueError("--warmup 不能为负数")
    if args.repeat < 1:
        raise ValueError("--repeat 至少为 1")
    if args.max_detections < 1:
        raise ValueError("--max-detections 至少为 1")

    requested = args.device.strip().lower()
    use_cuda = requested.startswith("cuda") or (requested == "auto" and torch.cuda.is_available())
    if use_cuda:
        # 峰值统计覆盖模型权重加载与全部推理过程；仅统计本进程的 CUDA 张量。
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    load_started = time.perf_counter()
    detector = GroundingDinoDetector(
        model_dir,
        device=args.device,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        max_detections=args.max_detections,
        nms_iou_threshold=None if args.no_nms else args.nms_iou,
    )
    model_load_ms = (time.perf_counter() - load_started) * 1000.0
    actual_cuda = str(detector.device).startswith("cuda")

    # 首次推理单独计时（可能包含算子初始化开销）。
    first_outcome, first_inference_ms = _timed_detection(detector, image)
    warmup_times: list[float] = []
    for _ in range(args.warmup):
        _, elapsed = _timed_detection(detector, image)
        warmup_times.append(elapsed)

    timed_outcomes: list[Any] = []
    steady_times: list[float] = []
    for _ in range(args.repeat):
        outcome, elapsed = _timed_detection(detector, image)
        timed_outcomes.append(outcome)
        steady_times.append(elapsed)
    final_outcome = timed_outcomes[-1]

    # 真实测量：PyTorch 分配器统计（不是模型自报或估算）。
    memory: dict[str, Any] = {
        "cuda_active": actual_cuda,
        "peak_allocated_mib": None,
        "peak_reserved_mib": None,
        "current_allocated_mib": None,
        "cuda_total_mib_after": None,
        "cuda_free_mib_after": None,
        "note": "CPU 模式不产生 CUDA 显存统计。" if not actual_cuda else "",
    }
    if actual_cuda:
        torch.cuda.synchronize()
        peak_allocated = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
        current_allocated = int(torch.cuda.memory_allocated())
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        memory.update(
            {
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved,
                "current_allocated_bytes": current_allocated,
                "peak_allocated_mib": _mib(peak_allocated),
                "peak_reserved_mib": _mib(peak_reserved),
                "current_allocated_mib": _mib(current_allocated),
                "cuda_total_mib_after": _mib(total_bytes),
                "cuda_free_mib_after": _mib(free_bytes),
                "scope": "PyTorch CUDA allocator，自加载模型前 reset_peak_memory_stats 起统计；含权重与激活。",
            }
        )

    run_dir = _make_run_dir(resolve_output_dir(args.output_dir), input_path)
    detections_path = run_dir / "detections.json"
    annotated_path = run_dir / "annotated.png"
    metrics_path = run_dir / "metrics.json"

    # 1) 与现有 DetectedObject 完全一致的检测结果 JSON（不包含耗时等额外顶层字段，可直接导入）。
    payload = {
        "schema_version": "1.0",
        "is_demo": image_is_demo,
        "notice": (
            "合成演示图片的本地零样本模型推理结果（演示数据，不是真实数据）；"
            "仅用于演示，不得作为真实观测录入。"
            if image_is_demo
            else "由 Grounding DINO Tiny 本地零样本推理生成，尚未经人工核验；"
            "请核对检测框与中文标签后再录入 ChronoSpace，不作为物理事实结论。"
        ),
        "objects": [item.model_dump(mode="json") for item in final_outcome.detections],
    }
    detections_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2) 检测框绘制预览（内存副本，不修改源图片）。
    annotations = [
        BoxAnnotation(
            bounding_box=item.bounding_box,
            label=f"{item.label} {item.confidence:.2f}",
            color=_COLORS_BY_CATEGORY.get(item.category, "#1D4ED8"),
        )
        for item in final_outcome.detections
    ]
    preview = render_annotations(image, annotations)
    preview.save(annotated_path, format="PNG")

    manifest = read_manifest(detector.model_dir)
    weights_hash = None
    if manifest and isinstance(manifest.get("files"), dict):
        weights_info = manifest["files"].get("model.safetensors")
        if isinstance(weights_info, dict):
            weights_hash = weights_info.get("sha256")
    device_details = _cuda_device_details(torch, detector.device)
    created_at = datetime.now(timezone.utc).isoformat()
    run_id = f"{run_dir.name}-{uuid4().hex[:8]}"
    timing = {
        "model_load_ms": round(model_load_ms, 3),
        "first_inference_ms": round(first_inference_ms, 3),
        "warmup_ms": [round(value, 3) for value in warmup_times],
        "warmup_runs": args.warmup,
        "steady_state": _timing_summary(steady_times),
        "definition": (
            "端到端耗时：图片预处理 + 模型前向 + 阈值后处理；GPU 计时前后 synchronize。"
            "first_inference_ms 包含首次算子初始化，steady_state 为 warmup 后的重复测量。"
        ),
    }
    diagnostics = {
        "raw_predictions_after_threshold": final_outcome.raw_prediction_count,
        "converted_detections": len(final_outcome.detections),
        "unmapped_labels": list(final_outcome.unmapped_labels),
        "skipped_unmapped": final_outcome.skipped_unmapped,
        "skipped_invalid": final_outcome.skipped_invalid,
        "truncated_by_max_detections": final_outcome.truncated,
    }
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at_utc": created_at,
        "image": {
            "input_path": str(input_path),
            "file_name": input_path.name,
            "width": image.width,
            "height": image.height,
            "is_demo": image_is_demo,
        },
        "model": {
            "name": MODEL_REPO_ID,
            "local_dir": str(detector.model_dir),
            "manifest_revision": manifest.get("revision") if manifest else None,
            "manifest_repo_id": manifest.get("repo_id") if manifest else None,
            "weights_sha256": weights_hash,
            "dtype": detector.dtype_name,
            "algorithm": detector.algorithm_name,
            "text_prompt": final_outcome.text_prompt,
            "target_classes": [
                {"category": target.category, "label": target.label}
                for target in TARGET_CLASSES
            ],
        },
        "thresholds": {
            "box_threshold": final_outcome.box_threshold,
            "text_threshold": final_outcome.text_threshold,
            "max_detections": args.max_detections,
            "nms_enabled": final_outcome.nms_iou_threshold is not None,
            "nms_iou_threshold": final_outcome.nms_iou_threshold,
            "nms_suppressed_count": final_outcome.nms_suppressed_count,
        },
        "device": {
            **device_details,
            "requested": args.device,
            "cuda_available": bool(torch.cuda.is_available()),
            "used_gpu": actual_cuda,
            "fallback_reason": detector.fallback_reason,
        },
        "timing": timing,
        "memory": memory,
        "detections": {
            "count": len(final_outcome.detections),
            "items": [item.model_dump(mode="json") for item in final_outcome.detections],
        },
        "diagnostics": diagnostics,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": package_version("transformers"),
            "tokenizers": package_version("tokenizers"),
            "safetensors": package_version("safetensors"),
            "huggingface_hub": package_version("huggingface-hub"),
            "numpy": package_version("numpy"),
            "Pillow": package_version("Pillow"),
        },
        "outputs": {
            "detections_json": str(detections_path),
            "annotated_png": str(annotated_path),
            "metrics_json": str(metrics_path),
        },
        "offline": {
            "local_files_only": True,
            "image_uploaded": False,
            "network_used_for_inference": False,
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        },
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------ 终端汇报 ------------------------------
    print("=" * 72)
    print("溯界 ChronoSpace · Grounding DINO Tiny 本地推理")
    print("=" * 72)
    print(f"图片：{input_path.name}（{image.width}×{image.height}，EXIF 方向已校正）")
    print(f"数据性质：{'合成演示图片（DEMO，is_demo=true）' if image_is_demo else '真实照片（is_demo=false）'}")
    device_line = (
        f"GPU / {device_details['name']} / 计算能力 {device_details.get('compute_capability')} / CUDA 构建 {device_details.get('torch_cuda_build')}"
        if actual_cuda
        else "CPU（备用模式）"
    )
    print(f"设备：{device_line}")
    if detector.fallback_reason:
        print(f"设备说明：{detector.fallback_reason}")
    print(f"模型：{MODEL_REPO_ID} @ {(manifest or {}).get('revision', '未找到清单（使用本地目录）')}")
    print(f"离线模式：HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}，local_files_only=True；图片未上传。")
    print(f"阈值：box_threshold={final_outcome.box_threshold}，text_threshold={final_outcome.text_threshold}")
    print(
        "同类别 NMS："
        + ("关闭" if final_outcome.nms_iou_threshold is None else f"IoU > {final_outcome.nms_iou_threshold:.2f} 抑制")
        + f"（本次抑制 {final_outcome.nms_suppressed_count} 个候选）"
    )
    print(f"提示词：{final_outcome.text_prompt}")
    print("-" * 72)
    print(f"模型加载耗时：{timing['model_load_ms']:.2f} ms")
    print(f"首次推理耗时：{timing['first_inference_ms']:.2f} ms（单独记录，包含算子初始化）")
    steady = timing["steady_state"]
    repeat = len(steady["runs_ms"])
    print(
        f"稳态推理耗时：平均 {steady['mean_ms']:.2f} ms，中位数 {steady['median_ms']:.2f} ms，"
        f"范围 {steady['min_ms']:.2f}–{steady['max_ms']:.2f} ms（warmup={args.warmup}，repeat={repeat}）"
    )
    if actual_cuda:
        print(
            f"峰值显存（PyTorch 统计）：allocated {memory['peak_allocated_mib']:.1f} MiB，"
            f"reserved {memory['peak_reserved_mib']:.1f} MiB"
        )
        print("  （统计含模型权重与推理激活；reserved 为 PyTorch 缓存分配器保留量，不是整卡系统占用。）")
    else:
        print("峰值显存：不适用（CPU 模式）")
    print("-" * 72)
    print(f"识别结果：{len(final_outcome.detections)} 个（阈值后原始预测 {final_outcome.raw_prediction_count} 个）")
    if final_outcome.detections:
        for index, item in enumerate(final_outcome.detections, start=1):
            box = ", ".join(f"{value:.4f}" for value in item.bounding_box)
            raw_label = item.attributes.get("raw_label", "")
            print(
                f"  {index:>2}. {item.label} [{item.category}] 置信度 {item.confidence:.4f} "
                f"检测框 [{box}] ← 模型短语“{raw_label}”"
            )
    else:
        print("  没有检测到超过阈值的优先目标（这是真实模型输出，未填充或伪造任何结果）。")
        print("  可尝试更清晰、包含完整物体的照片，或适当降低 --box-threshold / --text-threshold 后重试。")
    if final_outcome.skipped_unmapped:
        print(f"  未映射、未纳入 objects 的原始短语：{list(final_outcome.unmapped_labels)}")
    if final_outcome.skipped_invalid:
        print(f"  因检测框退化/数值非法跳过的预测：{final_outcome.skipped_invalid} 个")
    if final_outcome.truncated:
        print(f"  超过 --max-detections 被截断：{final_outcome.truncated} 个")
    print("-" * 72)
    print(f"检测 JSON（可导入格式）：{detections_path}")
    print(f"检测框标注图：{annotated_path}")
    print(f"耗时/显存指标 JSON：{metrics_path}")
    print("提示：这些是零样本模型结果，尚未经过人工确认；请核对预览图后再录入 ChronoSpace。")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grounding DINO Tiny 单张图片本地推理测试")
    parser.add_argument("image", help="本地图片路径（JPG/PNG/WEBP 等，仅在本机处理）")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto（优先 CUDA，否则 CPU）、cuda、cuda:N 或 cpu（默认 auto）",
    )
    parser.add_argument("--model-dir", default=None, help="本地模型目录（默认 models/grounding-dino-tiny）")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="输出根目录（默认 experiments/results/vision，已被 .gitignore 忽略）",
    )
    parser.add_argument("--box-threshold", type=float, default=0.30, help="检测框置信度阈值（默认 0.30）")
    parser.add_argument("--text-threshold", type=float, default=0.25, help="文本匹配阈值（默认 0.25）")
    parser.add_argument("--max-detections", type=int, default=50, help="最多保留的目标数（默认 50）")
    parser.add_argument("--nms-iou", type=float, default=0.45, help="同类别 NMS 的 IoU 阈值（默认 0.45；仅抑制 IoU 大于阈值者）")
    parser.add_argument("--no-nms", action="store_true", help="关闭同类别 NMS")
    parser.add_argument("--warmup", type=int, default=1, help="正式计时前的预热次数（默认 1）")
    parser.add_argument("--repeat", type=int, default=3, help="正式计时重复次数（默认 3）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_inference(args)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"推理测试失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
