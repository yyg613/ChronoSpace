"""Task 004 实际验收：四张真实桌面照片 DINO 检测 → SAM 2.1 Tiny 自动分割 → 草稿保存 → 原分辨率裁剪与对比图。

只写入独立实验库 experiments/vision_lab/lab.sqlite（升级前自动备份）及该目录下忽略的导出文件；
不修改主应用数据库，不上传照片，不把自动掩码标记为人工确认，不生成任何伪造的分割精度指标。

用法：
    $env:PYTHONPATH = "src"
    .\.venv-vision\Scripts\python.exe scripts\run_task004_acceptance.py
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chronospace.vision_lab.masks import (
    CONTEXT_MARGIN_DEFAULT,
    load_mask,
    load_oriented_rgb,
)
from chronospace.vision_lab.segmentation_service import SegmentationService
from chronospace.vision_lab.service import DEFAULT_PARAMS, LabService
from chronospace.vision_lab.vocabulary import color_for_category
from chronospace.vision.taxonomy import EXTENDED_TARGET_CLASSES


def _font(size: int = 24) -> Any:
    for candidate in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _draw_boxes_overlay(image: Image.Image, predictions: list[dict[str, Any]], title: str) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(30)
    width, height = base.size
    for pred in predictions:
        box = pred["bounding_box"]
        x1, y1, x2, y2 = box[0] * width, box[1] * height, box[2] * width, box[3] * height
        color = _rgb(color_for_category(pred["category"]))
        draw.rectangle([x1, y1, x2, y2], outline=color + (255,), width=max(3, width // 700))
        label = f'{pred["label"]} · {pred["category"]} · 检测 {float(pred["confidence"]):.3f}'
        text_y = max(0, y1 - 40)
        text_w = int(draw.textlength(label, font=font)) + 16
        draw.rectangle([x1, text_y, x1 + text_w, text_y + 38], fill=color + (235,))
        draw.text((x1 + 8, text_y + 2), label, fill=(255, 255, 255, 255), font=font)
    draw.rectangle([0, 0, width, 44], fill=(15, 23, 42, 185))
    draw.text((12, 4), title, fill=(255, 255, 255, 255), font=font)
    return Image.alpha_composite(base, overlay).convert("RGB")


def _draw_contour_overlay(image: Image.Image, mask: np.ndarray, color: str, title: str) -> Image.Image:
    base = image.convert("RGBA")
    arr = np.asarray(base).copy()
    mask_bool = mask.astype(bool)
    rgb = _rgb(color)
    arr[mask_bool, 0] = (arr[mask_bool, 0] * 0.45 + rgb[0] * 0.55).astype(np.uint8)
    arr[mask_bool, 1] = (arr[mask_bool, 1] * 0.45 + rgb[1] * 0.55).astype(np.uint8)
    arr[mask_bool, 2] = (arr[mask_bool, 2] * 0.45 + rgb[2] * 0.55).astype(np.uint8)
    padded = np.pad(mask_bool, 1, mode="constant", constant_values=False)
    eroded = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    boundary = mask_bool & ~eroded
    # 外扩 2 像素让原分辨率轮廓清晰可见
    thick = boundary.copy()
    for _ in range(2):
        prev = thick.copy()
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            shifted = np.zeros_like(prev)
            h, w = prev.shape
            ys = slice(max(0, dy), h + min(0, dy)); xs = slice(max(0, dx), w + min(0, dx))
            ys2 = slice(max(0, -dy), h + min(0, -dy)); xs2 = slice(max(0, -dx), w + min(0, -dx))
            shifted[ys, xs] = prev[ys2, xs2]
            thick |= shifted
    arr[thick] = (255, 255, 255, 255)
    overlay = Image.fromarray(arr, mode="RGBA")
    draw = ImageDraw.Draw(overlay)
    font = _font(30)
    draw.rectangle([0, 0, base.width, 44], fill=(15, 23, 42, 185))
    draw.text((12, 4), title, fill=(255, 255, 255, 255), font=font)
    return overlay.convert("RGB")


def _checkerboard(width: int, height: int, tile: int = 16) -> Image.Image:
    board = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(board)
    for yy in range(0, height, tile):
        for xx in range(0, width, tile):
            if ((xx // tile) + (yy // tile)) % 2 == 0:
                draw.rectangle([xx, yy, xx + tile - 1, yy + tile - 1], fill=(226, 232, 240))
    return board


def _cutout_thumbnail(cutout: Image.Image, max_size: tuple[int, int] = (390, 280)) -> Image.Image:
    rgba = cutout.convert("RGBA")
    rgba.thumbnail(max_size, Image.Resampling.LANCZOS)
    board = _checkerboard(rgba.width, rgba.height)
    board.paste(rgba, (0, 0), rgba)
    return board


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 004 四张真实照片分割与裁剪实际验收")
    parser.add_argument("--data-dir", default=None, help="独立实验数据目录（默认 experiments/vision_lab）")
    parser.add_argument("--dataset-dir", default=None, help="照片目录（默认 experiments/datasets/desktop）")
    parser.add_argument("--output-dir", default=None, help="验收产物目录（默认 experiments/vision_lab/exports/task004_acceptance）")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).resolve() if args.data_dir else PROJECT_ROOT / "experiments" / "vision_lab"
    dataset_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else PROJECT_ROOT / "experiments" / "datasets" / "desktop"
    output_dir = Path(args.output_dir).resolve() if args.output_dir else data_dir / "exports" / "task004_acceptance"
    if output_dir.exists():
        # 只清理本次验收自己的产物目录（已确认位于预期输出路径）。
        expected = (data_dir / "exports" / "task004_acceptance").resolve()
        if output_dir == expected:
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lab = LabService(dataset_dir=dataset_dir, data_dir=data_dir, device=args.device)
    if lab.store.last_backup_path:
        print(f"数据库升级前备份：{lab.store.last_backup_path}", flush=True)
    seg = SegmentationService(lab, device=args.device, warmup=True)
    images = lab.list_images()
    real_images = [image for image in images if not image.is_demo]
    if not real_images:
        print("数据集中没有真实照片，无法进行 Task 004 实际验收。", file=sys.stderr)
        return 1
    extended_spec = next(spec for spec in lab.list_vocabularies() if spec.vocab_id == "extended")
    print(f"真实照片 {len(real_images)} 张；词表：{extended_spec.name}；DINO 参数：{DEFAULT_PARAMS}", flush=True)

    # 在同一进程里先加载 DINO 与 SAM（预热完成后清空缓存并重置峰值），再开始组合推理计时。
    print("[1/4] 加载并预热 Grounding DINO 与 SAM 2.1 Tiny（保持两个模型同时驻留）…", flush=True)
    lab._load_detector()
    seg._ensure_model()
    import torch
    if str(seg.status().get("actual_device") or "").startswith("cuda"):
        seg._embedding_cache.clear()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    info = seg.model_info()
    status = seg.status()
    print(f"  DINO 加载次数={lab.model_load_count}（累计 {lab.model_load_ms_total:.0f} ms）；SAM 加载次数={status['model_load_count']}（累计 {status['model_load_total_ms'] if 'model_load_total_ms' in status else status['model_load_ms_total']:.0f} ms，预热 {status.get('warmup_ms')} ms，设备 {status.get('actual_device')}）", flush=True)
    if status.get("fallback_reason"):
        print(f"  设备回退：{status['fallback_reason']}", flush=True)

    summary: dict[str, Any] = {
        "task": "Task004-segmentation-crops-real-photo-acceptance",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "四张桌面真实照片；扩展词表 14 类；自动分割仅生成 DINO 框引导的模型掩码草稿，未人工确认，不计算分割精度。",
        "dataset_dir": str(dataset_dir),
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "dino_model": lab.model_info(),
        "sam_model": info,
        "dino_loaded_count": lab.model_load_count,
        "sam_loaded_count": status["model_load_count"],
        "sam_warmup_ms": status.get("warmup_ms"),
        "sam_actual_device": status.get("actual_device"),
        "context_margin": CONTEXT_MARGIN_DEFAULT,
        "images": [],
        "objects_csv": None,
        "notes": [
            "检测分数 = Grounding DINO 置信度；分割质量预测分数 = SAM 掩码候选 predicted IoU 估计；人工确认状态均为 False。",
            "自动分割质量只做真实可视化与尺寸/约束核验；没有人工确认标注，因此不输出 Precision/Recall/F1 或掩码 IoU 指标。",
            "transparent cutout 为原分辨率 RGBA；tight/context 为原分辨率 RGB PNG，不缩放不拉伸。",
        ],
    }

    combined_peak_alloc = 0.0
    combined_peak_reserved = 0.0
    objects_rows: list[dict[str, Any]] = []
    print("[2/4] 逐张运行 DINO 扩展词表检测 + SAM 自动分割（模型驻留同一进程；每图图像特征编码一次并缓存）…", flush=True)
    for image_index, image in enumerate(real_images, start=1):
        image_started = time.perf_counter()
        cuda_active = str(seg.status().get("actual_device") or "").startswith("cuda")
        if cuda_active:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        dino_started = time.perf_counter()
        run = lab.run_inference(
            image.image_key,
            extended_spec,
            box_threshold=float(DEFAULT_PARAMS["box_threshold"]),
            text_threshold=float(DEFAULT_PARAMS["text_threshold"]),
            nms_enabled=bool(DEFAULT_PARAMS["nms_enabled"]),
            nms_iou_threshold=float(DEFAULT_PARAMS["nms_iou_threshold"]),
            max_detections=int(DEFAULT_PARAMS["max_detections"]),
        )
        dino_wall_ms = (time.perf_counter() - dino_started) * 1000.0
        if cuda_active:
            torch.cuda.synchronize()
            combined_peak_alloc = max(combined_peak_alloc, float(torch.cuda.max_memory_allocated()) / 1024**2)
            combined_peak_reserved = max(combined_peak_reserved, float(torch.cuda.max_memory_reserved()) / 1024**2)
        final_preds = [pred for pred in run["raw_predictions"] if pred["included_in_final"]]
        sam_started = time.perf_counter()
        seg_result = seg.segment_auto(image.image_key, run["run_id"])
        sam_wall_ms = (time.perf_counter() - sam_started) * 1000.0
        if cuda_active:
            torch.cuda.synchronize()
            combined_peak_alloc = max(combined_peak_alloc, float(torch.cuda.max_memory_allocated()) / 1024**2)
            combined_peak_reserved = max(combined_peak_reserved, float(torch.cuda.max_memory_reserved()) / 1024**2)
        segments = seg_result["segments"]
        if len(segments) != len(final_preds):
            raise RuntimeError(f"{image.name}: SAM 分割数 {len(segments)} 与最终检测数 {len(final_preds)} 不一致")
        for segment in segments:
            mem = segment.get("memory") or {}
            combined_peak_alloc = max(combined_peak_alloc, float(mem.get("peak_allocated_mib") or 0.0))
            combined_peak_reserved = max(combined_peak_reserved, float(mem.get("peak_reserved_mib") or 0.0))
        work = [seg.work_from_segment(segment) for segment in segments]

        # 保存为草稿（不确认）并生成人工版本副本 + 三类原分辨率裁剪；原始模型掩码单独保留。
        saved = seg.save_mask_work(image.image_key, work, note="Task004真实照片自动分割验收草稿（未人工确认）")
        saved_work = {item["segmentation_id"]: item for item in seg.get_segmentation_work(image.image_key)}
        saved_revisions = {rev["segmentation_id"]: rev for rev in saved["revisions"]}

        folder = output_dir / Path(image.name).stem
        folder.mkdir(parents=True, exist_ok=True)
        rgb = load_oriented_rgb(image.path)
        boxes_image = _draw_boxes_overlay(
            rgb,
            final_preds,
            f'{image.name} | {extended_spec.name} | 原始检测框 {len(final_preds)} 个 | box 0.30 / text 0.25 / NMS 0.45',
        )
        boxes_rel = f"{folder.name}/{folder.name}_原始检测框.jpg"
        boxes_image.save(output_dir / boxes_rel, format="JPEG", quality=90, optimize=True)

        mask_items: list[dict[str, Any]] = []
        cutout_thumbs: list[tuple[str, Image.Image]] = []
        for ordinal, segment in enumerate(segments):
            seg_id = segment["segmentation_id"]
            work_item = saved_work.get(seg_id)
            if work_item is None:
                continue
            revision = saved_revisions.get(seg_id)
            if revision is None:
                continue
            mask_file = data_dir / segment["raw_mask_path"]
            mask_bool = load_mask(mask_file)
            color = color_for_category(segment["category"])
            category_en = segment["category"]
            base_name = f"{ordinal + 1:02d}_{category_en}"
            contour_image = _draw_contour_overlay(
                rgb,
                mask_bool,
                color,
                f'{image.name} | 轮廓 {ordinal + 1:02d} {segment["label"]} ({category_en}) | 检测 {float(segment.get("detection_confidence") or 0):.3f} | 质量预测 {float(segment.get("predicted_iou") or 0):.3f} | 未人工确认',
            )
            contour_rel = f"{folder.name}/{base_name}_分割轮廓.jpg"
            contour_image.save(output_dir / contour_rel, format="JPEG", quality=88, optimize=True)
            mask_rel_out = f"{folder.name}/{base_name}_模型掩码.png"
            shutil.copyfile(mask_file, output_dir / mask_rel_out)

            crop_files = (revision.get("crops") or {}).get("files") or {}
            crop_rels: dict[str, str] = {}
            for kind in ("tight", "context", "cutout"):
                source = data_dir / crop_files[kind]
                filename = {"tight": "原始矩形裁剪.png", "context": "扩展12%裁剪.png", "cutout": "透明背景抠图.png"}[kind]
                rel = f"{folder.name}/{base_name}_{filename}"
                shutil.copyfile(source, output_dir / rel)
                crop_rels[kind] = rel
            cutout_img = Image.open(data_dir / crop_files["cutout"])
            cutout_thumbs.append((f"{ordinal + 1:02d} {segment['label']} {float(segment.get('predicted_iou') or 0):.2f}", cutout_img.copy()))
            item = {
                "ordinal": ordinal,
                "label": segment["label"],
                "category": category_en,
                "segmentation_id": seg_id,
                "run_id": run["run_id"],
                "prediction_ordinal": segment.get("prediction_ordinal"),
                "detection_confidence": segment.get("detection_confidence"),
                "predicted_iou": segment.get("predicted_iou"),
                "quality_scores": segment.get("quality_scores"),
                "mask_area_px": segment.get("mask_area_px"),
                "mask_bbox": segment.get("mask_bbox"),
                "source": segment.get("source"),
                "human_confirmed": False,
                "mask_revision": revision["revision_number"],
                "mask_id": revision["mask_id"],
                "timing": segment.get("timing"),
                "memory": segment.get("memory"),
                "artifacts": {
                    "raw_detection_box_overlay": boxes_rel,
                    "contour_overlay": contour_rel,
                    "model_mask_png": mask_rel_out,
                    "tight": crop_rels["tight"],
                    "context": crop_rels["context"],
                    "transparent_cutout": crop_rels["cutout"],
                    "cutout_size": list(cutout_img.size),
                    "tight_size": list((revision.get("crops") or {}).get("sizes", {}).get("tight") or []),
                    "context_size": list((revision.get("crops") or {}).get("sizes", {}).get("context") or []),
                },
            }
            mask_items.append(item)
            objects_rows.append(
                {
                    "image": image.name,
                    "ordinal": ordinal + 1,
                    "label": segment["label"],
                    "category": category_en,
                    "detection_confidence": round(float(segment.get("detection_confidence") or 0), 4),
                    "predicted_iou_quality": round(float(segment.get("predicted_iou") or 0), 4),
                    "human_confirmed": False,
                    "mask_area_px": segment.get("mask_area_px"),
                    "mask_bbox": json.dumps(segment.get("mask_bbox"), ensure_ascii=False),
                    "cutout_w": cutout_img.width,
                    "cutout_h": cutout_img.height,
                    "cutout_mode": cutout_img.mode,
                    "segmentation_id": seg_id,
                    "mask_id": revision["mask_id"],
                    "revision_number": revision["revision_number"],
                    "source": segment.get("source"),
                    "artifact_contour": contour_rel,
                    "artifact_cutout": crop_rels["cutout"],
                }
            )

        # 每张图生成裁剪抠图 contact sheet，便于直观看到真实分割效果。
        cols = 3
        tile_w, tile_h = 420, 340
        rows = max(1, (len(cutout_thumbs) + cols - 1) // cols)
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (255, 255, 255))
        sheet_draw = ImageDraw.Draw(sheet)
        sheet_font = _font(21)
        for idx, (caption, cutout_img) in enumerate(cutout_thumbs):
            col, row = idx % cols, idx // cols
            thumb = _cutout_thumbnail(cutout_img)
            ox, oy = col * tile_w, row * tile_h
            sheet.paste(thumb, (ox + (tile_w - thumb.width) // 2, oy + 44 + (280 - thumb.height) // 2))
            sheet_draw.text((ox + 10, oy + 10), caption, fill=(23, 32, 51), font=sheet_font)
        sheet_rel = f"{folder.name}/{folder.name}_透明抠图总览.jpg"
        sheet.save(output_dir / sheet_rel, format="JPEG", quality=90)

        image_record = {
            "image_key": image.image_key,
            "name": image.name,
            "sha256": image.sha256,
            "width": image.width,
            "height": image.height,
            "is_demo": bool(image.is_demo),
            "dino_run_id": run["run_id"],
            "config_id": run["config_id"],
            "config_name": run["config_name"],
            "dino_final_count": len(final_preds),
            "dino_nms_suppressed_count": run["diagnostics"].get("nms_suppressed_count"),
            "dino_inference_ms": run["timing"].get("inference_ms"),
            "dino_wall_ms": round(dino_wall_ms, 3),
            "dino_memory": run["memory"],
            "sam_mask_count": len(segments),
            "sam_wall_ms": round(sam_wall_ms, 3),
            "sam_first_encode_ms": segments[0]["timing"]["encode_ms"] if segments else None,
            "sam_decode_ms": [round(float(seg["timing"]["decode_ms"]), 3) for seg in segments],
            "sam_cached_embedding_flags": [bool(seg["timing"]["cached_embedding"]) for seg in segments],
            "sam_peak_allocated_mib_max": max((float((seg.get("memory") or {}).get("peak_allocated_mib") or 0) for seg in segments), default=0.0),
            "sam_peak_reserved_mib_max": max((float((seg.get("memory") or {}).get("peak_reserved_mib") or 0) for seg in segments), default=0.0),
            "save_result": {"saved": saved["saved"], "deactivated": saved["deactivated"], "skipped": saved["skipped"]},
            "objects": mask_items,
            "artifacts": {"boxes_overlay": boxes_rel, "cutout_contact_sheet": sheet_rel},
            "image_elapsed_ms": round((time.perf_counter() - image_started) * 1000.0, 3),
        }
        summary["images"].append(image_record)
        print(
            f"  [{image_index}/{len(real_images)}] {image.name}: DINO {len(final_preds)} 框 / SAM {len(segments)} 掩码；"
            f"DINO {float(run['timing']['inference_ms']):.1f} ms，SAM 总墙钟 {sam_wall_ms:.1f} ms，"
            f"SAM 首框编码 {segments[0]['timing']['encode_ms']} ms（缓存={segments[0]['timing']['cached_embedding']}），"
            f"单框组合峰值 {max((float((seg.get('memory') or {}).get('peak_allocated_mib') or 0) for seg in segments), default=0):.1f} MiB，保存 {saved['saved']} 个草稿版本",
            flush=True,
        )

    if str(seg.status().get("actual_device") or "").startswith("cuda"):
        torch.cuda.synchronize()
        summary["combined_pipeline_memory_mib"] = {
            "peak_allocated_mib": round(combined_peak_alloc, 3),
            "peak_reserved_mib": round(combined_peak_reserved, 3),
            "scope": "同一进程同时加载 Grounding DINO Tiny 与 SAM 2.1 Tiny 后，覆盖四图 DINO 推理与 SAM 图像编码/掩码解码全过程的 torch.cuda.max_memory_allocated() 峰值（含两模型权重与缓存嵌入）；在每次 DINO 推理和每次 SAM 调用后采样取最大。",
        }
        summary["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "total_memory_mib": round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 1),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
    else:
        summary["combined_pipeline_memory_mib"] = {
            "peak_allocated_mib": None,
            "peak_reserved_mib": None,
            "scope": "CPU 模式，无 CUDA 分配数据。",
        }

    total_objects = len(objects_rows)
    summary["totals"] = {
        "images": len(real_images),
        "dino_final_boxes": sum(item["dino_final_count"] for item in summary["images"]),
        "sam_masks_drafts": total_objects,
        "human_confirmed_masks": 0,
        "dino_load_count_total": lab.model_load_count,
        "sam_load_count_total": seg.status()["model_load_count"],
        "dino_mean_inference_ms": round(
            sum(float(item["dino_inference_ms"]) for item in summary["images"]) / len(summary["images"]), 3
        ),
        "sam_mean_wall_ms": round(sum(float(item["sam_wall_ms"]) for item in summary["images"]) / len(summary["images"]), 3),
        "sam_decode_ms_mean": round(
            sum(float(v) for item in summary["images"] for v in item["sam_decode_ms"]) / max(1, total_objects), 3
        ),
        "all_masks_draft_unconfirmed": True,
        "evaluation_note": "没有人工确认掩码/真值，不能计算真实分割 IoU、精确率或召回率；本报告只记录真实模型推理输出与耗时显存。",
    }

    objects_csv = output_dir / "objects.csv"
    if objects_rows:
        with objects_csv.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(objects_rows[0].keys()))
            writer.writeheader()
            writer.writerows(objects_rows)
    summary["objects_csv"] = objects_csv.name

    # 人工确认状态与识别接口核验（未确认应该为空；但草稿存在）
    summary["recognition_interface_check"] = {
        "confirmed_objects_exposed": sum(len(seg.list_recognition_objects(image.image_key, only_confirmed=True)) for image in real_images),
        "draft_objects_exposed_if_requested": sum(len(seg.list_recognition_objects(image.image_key, only_confirmed=False)) for image in real_images),
    }
    summary["lab_db_counts_after"] = {
        "dino_runs": len(lab.store.list_runs()),
        "annotation_revisions": len(lab.store.list_annotation_revisions()),
        "annotation_history": len(lab.store.list_history()),
        "segmentations": len(lab.store.list_segmentations()),
        "mask_revisions": len(lab.store.list_mask_revisions()),
        "mask_history": len(lab.store.list_mask_history()),
        "backup_created_for_upgrade": lab.store.last_backup_path.name if lab.store.last_backup_path else None,
    }
    (output_dir / "acceptance_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "acceptance_manifest.json").write_text(
        json.dumps(
            {
                "task": summary["task"],
                "generated_at_utc": summary["generated_at_utc"],
                "dino_model": summary["dino_model"],
                "sam_model": summary["sam_model"],
                "images": summary["images"],
                "totals": summary["totals"],
                "combined_pipeline_memory_mib": summary["combined_pipeline_memory_mib"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[3/4] 报告写入完成。", flush=True)
    print(json.dumps({k: summary[k] for k in ("totals", "combined_pipeline_memory_mib", "recognition_interface_check", "lab_db_counts_after")}, ensure_ascii=False, indent=2), flush=True)
    print(f"[4/4] 产物目录：{output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
