"""Task 004：SAM 2.1 Tiny 本地分割、交互提示、掩码版本与裁剪导出服务。

本模块顶层不导入 torch / transformers；只有真实执行分割时才在视觉环境内加载
本地 SAM 2.1 Tiny。模型预测掩码（segmentations）与人工修正确认版本
（mask_revisions）分别只追加保存，原始 DMask 文件不被覆盖。
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import re
import shutil
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from chronospace.vision.runtime import package_version, sha256_file
from chronospace.vision.sam_runtime import (
    SAM_MANIFEST_FILENAME,
    missing_sam_model_files,
    read_sam_manifest,
    resolve_sam_model_dir,
)
from chronospace.vision_lab.masks import (
    CONTEXT_MARGIN_DEFAULT,
    build_crop_set,
    load_mask,
    load_oriented_rgb,
    mask_bbox_normalized,
    normalize_box,
    normalize_point,
    save_mask_png,
)
from chronospace.vision_lab.service import DatasetImage, LabService
from chronospace.vision_lab.storage import ExperimentStore, utc_now


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


class SegmentationService:
    """SAM 2.1 Tiny 分割服务；与 ``LabService`` 共享独立实验库/数据集，不触碰主库。"""

    def __init__(
        self,
        lab: LabService | None = None,
        *,
        dataset_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        model_dir: str | Path | None = None,
        sam_model_dir: str | Path | None = None,
        device: str | None = None,
        max_cached_images: int = 4,
        warmup: bool = True,
    ) -> None:
        if lab is None:
            lab = LabService(
                dataset_dir=dataset_dir,
                data_dir=data_dir,
                model_dir=model_dir,
                device=device or "auto",
            )
        self.lab = lab
        self.store: ExperimentStore = lab.store
        self.data_dir = Path(lab.data_dir)
        self.sam_model_dir = resolve_sam_model_dir(sam_model_dir)
        self.device_requested = device or lab.device or "auto"
        self.max_cached_images = max(1, int(max_cached_images))
        self._warmup_enabled = bool(warmup)
        self._lock = threading.RLock()
        self._torch: Any = None
        self._processor: Any = None
        self._model: Any = None
        self._device_actual: str | None = None
        self.fallback_reason: str | None = None
        self.model_load_count = 0
        self.model_load_ms_total = 0.0
        self.warmup_ms: float | None = None
        self._embedding_cache: "OrderedDict[tuple[str, int, int], dict[str, Any]]" = OrderedDict()
        self._manifest = read_sam_manifest(self.sam_model_dir)

    # ----------------------------------------------------------------- model
    def model_info(self) -> dict[str, Any]:
        manifest = self._manifest or {}
        files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
        weights = files.get("model.safetensors") if isinstance(files, dict) else None
        weights_sha = weights.get("sha256") if isinstance(weights, dict) else None
        return {
            "name": "facebook/sam2.1-hiera-tiny",
            "repo_id": manifest.get("repo_id") or "facebook/sam2.1-hiera-tiny",
            "revision": manifest.get("revision") or "de431c4043854a71d8101e17995dfe596bf101a5",
            "license": manifest.get("license") or "Apache-2.0",
            "weights_sha256": weights_sha,
            "local_dir": str(self.sam_model_dir),
            "algorithm": "sam2.1-hiera-tiny-local-v1",
            "weights_filename": "model.safetensors",
        }

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._model is not None,
            "requested_device": self.device_requested,
            "actual_device": self._device_actual,
            "fallback_reason": self.fallback_reason,
            "model_load_count": self.model_load_count,
            "model_load_ms_total": round(self.model_load_ms_total, 3),
            "warmup_ms": None if self.warmup_ms is None else round(self.warmup_ms, 3),
            "cached_images": len(self._embedding_cache),
            "cached_keys": [key[0][:12] for key in self._embedding_cache.keys()],
            "max_cached_images": self.max_cached_images,
        }

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        missing = missing_sam_model_files(self.sam_model_dir)
        if missing:
            raise FileNotFoundError(
                f"本地 SAM 模型不完整：{self.sam_model_dir}；缺少 {', '.join(missing)}。"
                "请运行 setup_vision.ps1 或 scripts/download_sam_model.py；推理阶段不会联网下载。"
            )
        with self._lock:
            if self._model is not None:
                return
            import torch  # noqa: PLC0415 仅在视觉环境真实推理时导入

            self._torch = torch
            from transformers import Sam2Model, Sam2Processor  # noqa: PLC0415

            try:
                import transformers  # noqa: PLC0415

                transformers.logging.set_verbosity_error()
            except Exception:
                pass
            started = time.perf_counter()
            self._processor = Sam2Processor.from_pretrained(str(self.sam_model_dir), local_files_only=True)
            model = Sam2Model.from_pretrained(str(self.sam_model_dir), local_files_only=True)
            requested = self.device_requested.strip().lower()
            selected = "cuda" if (requested == "auto" and torch.cuda.is_available()) else ("cpu" if requested == "auto" else requested)
            if selected not in {"cpu", "cuda"} and not selected.startswith("cuda:"):
                raise ValueError("device 必须为 auto、cpu、cuda 或 cuda:N")
            if selected.startswith("cuda"):
                if not torch.cuda.is_available():
                    raise RuntimeError("SAM 请求使用 CUDA，但当前 PyTorch 没有可用 GPU；请使用 CPU 备用模式。")
                try:
                    model = model.to(selected)
                except Exception as exc:
                    if requested != "auto":
                        raise RuntimeError(f"SAM 模型无法移动到 {selected}：{type(exc).__name__}: {exc}") from exc
                    self.fallback_reason = f"SAM CUDA 初始化失败（{type(exc).__name__}），已回退 CPU 备用模式。"
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    selected = "cpu"
                    model = model.to("cpu")
            else:
                if requested == "auto":
                    self.fallback_reason = "CUDA 不可用，SAM 使用 CPU 备用模式。"
                model = model.to("cpu")
            model.eval()
            self._model = model
            self._device_actual = selected
            elapsed = (time.perf_counter() - started) * 1000.0
            self.model_load_ms_total += elapsed
            self.model_load_count += 1
            if self._warmup_enabled:
                self._warmup_model()

    def _warmup_model(self) -> None:
        """首次真实分割前预热图像编码器/掩码解码器，避免把 CUDA 初始化计入用户首图。"""

        torch = self._torch
        started = time.perf_counter()
        blank = Image.new("RGB", (512, 512), (127, 128, 130))
        try:
            with torch.inference_mode():
                encoded = self._processor(images=blank, return_tensors="pt")
                pixel_values = encoded["pixel_values"].to(self._device_actual)
                embeddings = self._model.get_image_embeddings(pixel_values)
                prompt_inputs = self._processor(
                    images=None,
                    original_sizes=encoded["original_sizes"],
                    input_boxes=[[[100.0, 100.0, 400.0, 400.0]]],
                    return_tensors="pt",
                )
                prompt_tensors = {
                    key: value.to(self._device_actual) if hasattr(value, "to") else value
                    for key, value in prompt_inputs.items()
                }
                forward_kwargs = {
                    key: value
                    for key, value in prompt_tensors.items()
                    if key not in {"original_sizes", "reshaped_input_sizes"}
                }
                self._model(image_embeddings=embeddings, multimask_output=True, **forward_kwargs)
                if self._device_actual and str(self._device_actual).startswith("cuda"):
                    torch.cuda.synchronize()
        except Exception:
            # 预热不改变推理正确性；若预热失败，真实推理仍会给出错误或结果。
            pass
        self.warmup_ms = (time.perf_counter() - started) * 1000.0

    def _cache_key(self, image: DatasetImage) -> tuple[str, int, int]:
        return (image.sha256, int(image.width), int(image.height))

    def _get_embedding(
        self, image: DatasetImage, rgb: Image.Image | None = None
    ) -> tuple[dict[str, Any], bool]:
        key = self._cache_key(image)
        cached = self._embedding_cache.get(key)
        if cached is not None:
            self._embedding_cache.move_to_end(key)
            return cached, True
        torch = self._torch
        if rgb is None:
            rgb = load_oriented_rgb(image.path)
        started = time.perf_counter()
        with torch.inference_mode():
            encoded = self._processor(images=rgb, return_tensors="pt")
            pixel_values = encoded["pixel_values"].to(self._device_actual)
            embeddings = self._model.get_image_embeddings(pixel_values)
            if str(self._device_actual).startswith("cuda"):
                torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - started) * 1000.0
        entry = {
            "embeddings": embeddings,
            "original_sizes": encoded["original_sizes"].detach().cpu(),
            "encode_ms": encode_ms,
        }
        self._embedding_cache[key] = entry
        while len(self._embedding_cache) > self.max_cached_images:
            self._embedding_cache.popitem(last=False)
        return entry, False

    # ---------------------------------------------------------- prompt + SAM
    def _prompt_tensors(
        self,
        *,
        original_sizes: Any,
        width: int,
        height: int,
        positive_points: Sequence[Sequence[float]],
        negative_points: Sequence[Sequence[float]],
        box_prompt: Sequence[float] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        points_pixels: list[list[float]] = []
        labels: list[int] = []
        for point in positive_points:
            x, y = normalize_point(point)
            points_pixels.append([x * width, y * height])
            labels.append(1)
        for point in negative_points:
            x, y = normalize_point(point)
            points_pixels.append([x * width, y * height])
            labels.append(0)
        kwargs: dict[str, Any] = {
            "images": None,
            "original_sizes": original_sizes,
            "return_tensors": "pt",
        }
        if points_pixels:
            kwargs["input_points"] = [[points_pixels]]
            kwargs["input_labels"] = [[labels]]
        if box_prompt is not None:
            x1, y1, x2, y2 = normalize_box(box_prompt)
            kwargs["input_boxes"] = [[[x1 * width, y1 * height, x2 * width, y2 * height]]]
        if not points_pixels and box_prompt is None:
            raise ValueError("SAM 至少需要一个正向提示点、排除提示点或矩形框提示")
        prompt_inputs = self._processor(**kwargs)
        moved: dict[str, Any] = {}
        for key, value in prompt_inputs.items():
            if key in {"original_sizes", "reshaped_input_sizes"}:
                continue
            moved[key] = value.to(self._device_actual) if hasattr(value, "to") else value
        return moved, {"points_pixels": points_pixels, "labels": labels}

    def _run_segmentation(
        self,
        image: DatasetImage,
        *,
        positive_points: Sequence[Sequence[float]] = (),
        negative_points: Sequence[Sequence[float]] = (),
        box_prompt: Sequence[float] | None = None,
        category: str,
        label: str,
        source: str,
        run_id: str | None = None,
        prediction_ordinal: int | None = None,
        prediction_id: str | None = None,
        detection_box: Sequence[float] | None = None,
        detection_confidence: float | None = None,
    ) -> dict[str, Any]:
        """运行一次 SAM 推理（不写入数据库），返回完整段记录与掩码。"""

        if not str(category).strip() or not str(label).strip():
            raise ValueError("分割对象的类别代码与中文名称不能为空")
        pos = [normalize_point(p) for p in positive_points]
        neg = [normalize_point(p) for p in negative_points]
        box = normalize_box(box_prompt) if box_prompt is not None else None
        self._ensure_model()
        assert self._model is not None and self._processor is not None and self._torch is not None
        torch = self._torch
        with self._lock:
            if str(self._device_actual).startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            entry, cache_hit = self._get_embedding(image)
            prompt_tensors, prompt_debug = self._prompt_tensors(
                original_sizes=entry["original_sizes"],
                width=image.width,
                height=image.height,
                positive_points=pos,
                negative_points=neg,
                box_prompt=box,
            )
            decode_started = time.perf_counter()
            with torch.inference_mode():
                outputs = self._model(
                    image_embeddings=entry["embeddings"],
                    multimask_output=True,
                    **prompt_tensors,
                )
                if str(self._device_actual).startswith("cuda"):
                    torch.cuda.synchronize()
                pred_masks = outputs.pred_masks.detach().cpu()
                iou_tensor = outputs.iou_scores
                if iou_tensor is None:
                    scores = [0.0] * int(pred_masks.shape[2])
                else:
                    scores = [float(x) for x in iou_tensor.detach().float().reshape(-1).cpu().tolist()]
                best_index = max(range(len(scores)), key=lambda index: scores[index]) if scores else 0
                selected_pred = pred_masks[:, :, best_index : best_index + 1, :, :]
                masks = self._processor.post_process_masks(
                    selected_pred,
                    entry["original_sizes"],
                    binarize=True,
                )
                mask_tensor = masks[0]
                mask_np = np.asarray(mask_tensor.detach().cpu().numpy() if hasattr(mask_tensor, "detach") else mask_tensor)
                mask_np = np.squeeze(mask_np)
                if mask_np.ndim != 2:
                    raise RuntimeError(f"SAM 后处理掩码维度异常：{mask_np.shape}")
                mask = mask_np.astype(bool)
                if mask.shape != (image.height, image.width):
                    raise RuntimeError(
                        f"SAM 掩码尺寸 {mask.shape} 与原图方向校正后的尺寸 {(image.height, image.width)} 不一致"
                    )
                area = int(mask.sum())
                if area <= 0:
                    raise RuntimeError("SAM 未生成有效掩码（面积为 0）；请调整提示点/框。")
                if str(self._device_actual).startswith("cuda"):
                    torch.cuda.synchronize()
            decode_ms = (time.perf_counter() - decode_started) * 1000.0
            total_ms = (time.perf_counter() - started) * 1000.0
            memory: dict[str, Any] = {
                "cuda_active": str(self._device_actual).startswith("cuda"),
                "peak_allocated_mib": None,
                "peak_reserved_mib": None,
                "scope": "SAM 分割调用的 PyTorch CUDA 分配器峰值；含 SAM 权重、缓存嵌入（如有）与本次解码。",
            }
            if memory["cuda_active"]:
                memory["peak_allocated_mib"] = round(float(torch.cuda.max_memory_allocated()) / 1024**2, 3)
                memory["peak_reserved_mib"] = round(float(torch.cuda.max_memory_reserved()) / 1024**2, 3)
        segmentation_id = uuid.uuid4().hex
        mask_bbox = mask_bbox_normalized(mask)
        mask_dir = self.data_dir / "masks" / "model" / image.sha256[:12]
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_path = mask_dir / f"{segmentation_id}.png"
        save_mask_png(mask, mask_path)
        mask_sha = sha256_file(mask_path)
        record: dict[str, Any] = {
            "segmentation_id": segmentation_id,
            "image_key": image.image_key,
            "image_sha256": image.sha256,
            "is_demo": bool(image.is_demo),
            "source": source,
            "run_id": run_id,
            "prediction_ordinal": prediction_ordinal,
            "prediction_id": prediction_id,
            "category": str(category).strip(),
            "label": str(label).strip(),
            "detection_confidence": detection_confidence,
            "detection_box": list(detection_box) if detection_box is not None else None,
            "box_prompt": box,
            "positive_points": pos,
            "negative_points": neg,
            "mask_bbox": mask_bbox,
            "raw_mask_path": mask_path.relative_to(self.data_dir).as_posix(),
            "raw_mask_sha256": mask_sha,
            "width": int(image.width),
            "height": int(image.height),
            "mask_area_px": area,
            "predicted_iou": float(scores[best_index]) if scores else None,
            "quality_scores": scores,
            "selected_mask_index": int(best_index),
            "model": self.model_info(),
            "params": {
                "multimask_output": True,
                "selection": "highest_predicted_iou",
                "mask_threshold": 0.0,
                "binarize": True,
                "prompt_format": "normalized points [x,y]; box [x1,y1,x2,y2] in EXIF-oriented original pixel space",
            },
            "timing": {
                "encode_ms": round(entry["encode_ms"], 3) if not cache_hit else 0.0,
                "decode_ms": round(decode_ms, 3),
                "total_ms": round(total_ms, 3),
                "cached_embedding": bool(cache_hit),
                "model_load_ms_cumulative": round(self.model_load_ms_total, 3),
                "warmup_ms": None if self.warmup_ms is None else round(self.warmup_ms, 3),
                "definition": "encode_ms 只在图像特征首次编码时产生；decode_ms 包含提示编码+掩码解码器+后处理；GPU 计时前后 synchronize。",
            },
            "memory": memory,
            "created_at": utc_now(),
        }
        self.store.insert_segmentation(record)
        saved = self.store.get_segmentation(segmentation_id)
        if saved is None:  # pragma: no cover
            raise RuntimeError("SAM 分割记录写入实验库后无法读回")
        saved["mask"] = mask  # 仅内部/预览传递，不写入 JSON
        saved["_prompt_debug"] = prompt_debug
        return saved

    # ------------------------------------------------------- public inference
    def segment_auto(
        self,
        image_key: str,
        run_id: str | None = None,
        *,
        existing_keys: set[tuple[str, int]] | None = None,
        only_ordinals: set[int] | None = None,
    ) -> dict[str, Any]:
        """使用 Grounding DINO 最终检测框作为 SAM 输入提示，逐框生成模型预测掩码。"""

        image = self.lab.get_image(image_key)
        run = self.lab.get_run(run_id) if run_id else self.lab.latest_run_for_image(image_key)
        if run is None:
            raise ValueError("该图片尚无 Grounding DINO 运行记录，请先在左侧运行检测模型。")
        if run["image_key"] != image_key:
            raise ValueError("所选 Grounding DINO 运行不属于当前图片")
        if run["image_sha256"] != image.sha256:
            raise ValueError("DINO 运行对应的图片内容已变化（SHA-256 不一致），请重新运行检测后再分割。")
        existing = set(existing_keys or set())
        final_predictions = [p for p in run["raw_predictions"] if p.get("included_in_final")]
        segments: list[dict[str, Any]] = []
        skipped = 0
        for pred in final_predictions:
            ordinal = int(pred["ordinal"])
            if only_ordinals is not None and ordinal not in only_ordinals:
                continue
            if (run["run_id"], ordinal) in existing:
                skipped += 1
                continue
            segment = self._run_segmentation(
                image,
                box_prompt=pred["bounding_box"],
                category=pred["category"],
                label=pred["label"],
                source="auto_box",
                run_id=run["run_id"],
                prediction_ordinal=ordinal,
                prediction_id=pred.get("prediction_id"),
                detection_box=pred["bounding_box"],
                detection_confidence=float(pred["confidence"]),
            )
            segments.append(segment)
            existing.add((run["run_id"], ordinal))
        return {
            "image_key": image_key,
            "run_id": run["run_id"],
            "config_id": run["config_id"],
            "config_name": run["config_name"],
            "segments": segments,
            "skipped": skipped,
            "final_predictions_total": len(final_predictions),
        }

    def segment_single_prediction(self, image_key: str, run_id: str, ordinal: int) -> dict[str, Any]:
        """单个 DINO 检测框自动分割（供单物体分割按钮使用）。"""

        return self.segment_auto(image_key, run_id, only_ordinals={int(ordinal)})

    def segment_interactive(
        self,
        image_key: str,
        *,
        category: str,
        label: str,
        positive_points: Sequence[Sequence[float]] = (),
        negative_points: Sequence[Sequence[float]] = (),
        box_prompt: Sequence[float] | None = None,
        detection_meta: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        prediction_ordinal: int | None = None,
        prediction_id: str | None = None,
        detection_box: Sequence[float] | None = None,
        detection_confidence: float | None = None,
    ) -> dict[str, Any]:
        """交互式分割：正向点/排除点/矩形框任意组合，可独立处理 DINO 漏检目标。"""

        image = self.lab.get_image(image_key)
        meta = dict(detection_meta or {})
        if not run_id and meta.get("run_id"):
            run_id = meta.get("run_id")
        if prediction_ordinal is None and meta.get("prediction_ordinal") is not None:
            prediction_ordinal = meta.get("prediction_ordinal")
        if prediction_id is None and meta.get("prediction_id"):
            prediction_id = meta.get("prediction_id")
        if detection_box is None and meta.get("detection_box") is not None:
            detection_box = meta.get("detection_box")
        if detection_confidence is None and meta.get("detection_confidence") is not None:
            detection_confidence = meta.get("detection_confidence")
        if meta.get("image_sha256") and meta["image_sha256"] != image.sha256:
            raise ValueError("所选检测链接的图片内容已变化，请重新选择或重新检测。")
        points = [normalize_point(p) for p in positive_points] + [normalize_point(p) for p in negative_points]
        box = normalize_box(box_prompt) if box_prompt is not None else None
        if not points and box is None:
            raise ValueError("至少需要一个正向点、排除点或矩形框提示")
        if box is not None and points:
            source = "interactive_points_box"
        elif box is not None:
            source = "interactive_box"
        else:
            source = "interactive_points"
        return self._run_segmentation(
            image,
            positive_points=positive_points,
            negative_points=negative_points,
            box_prompt=box,
            category=category,
            label=label,
            source=source,
            run_id=run_id,
            prediction_ordinal=prediction_ordinal,
            prediction_id=prediction_id,
            detection_box=detection_box,
            detection_confidence=None if detection_confidence is None else float(detection_confidence),
        )

    # ------------------------------------------------------------ work/load
    def _work_from_revision(self, revision: Mapping[str, Any], segment: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "mask_id": revision["mask_id"],
            "revision_number": int(revision["revision_number"]),
            "saved_revision": int(revision["revision_number"]),
            "segmentation_id": revision["segmentation_id"],
            "auto_segmentation_id": revision.get("auto_segmentation_id"),
            "category": revision["category"],
            "label": revision["label"],
            "bbox": list(revision["box"]),
            "box_prompt": segment.get("box_prompt"),
            "detection_box": segment.get("detection_box"),
            "positive_points": [list(p) for p in segment.get("positive_points") or []],
            "negative_points": [list(p) for p in segment.get("negative_points") or []],
            "predicted_iou": segment.get("predicted_iou"),
            "quality_scores": list(segment.get("quality_scores") or []),
            "mask_area_px": int(segment.get("mask_area_px") or 0),
            "mask_path": segment["raw_mask_path"],
            "raw_mask_sha256": segment["raw_mask_sha256"],
            "source": segment["source"],
            "run_id": segment.get("run_id"),
            "prediction_ordinal": segment.get("prediction_ordinal"),
            "prediction_id": segment.get("prediction_id"),
            "detection_confidence": segment.get("detection_confidence"),
            "width": segment.get("width"),
            "height": segment.get("height"),
            "confirmed": revision["status"] == "confirmed",
            "status": revision["status"],
            "human_edited": bool(revision["human_edited"]),
            "human_mask_path": revision["human_mask_path"],
            "human_mask_sha256": revision["human_mask_sha256"],
            "crops": copy.deepcopy(revision.get("crops") or {}),
            "note": revision.get("note", ""),
            "active": True,
            "saved": True,
        }

    def get_segmentation_work(self, image_key: str) -> list[dict[str, Any]]:
        """从实验库加载某图片最新且 active 的掩码版本，转换为工作区列表。"""

        revisions = self.store.latest_mask_revisions(image_key, active_only=True)
        work: list[dict[str, Any]] = []
        for revision in revisions:
            segment = self.store.get_segmentation(revision["segmentation_id"])
            if segment is None:
                continue
            work.append(self._work_from_revision(revision, segment))
        return work

    @staticmethod
    def new_mask_work(category: str, label: str) -> dict[str, Any]:
        return {
            "mask_id": f"mask-{uuid.uuid4().hex[:12]}",
            "revision_number": None,
            "saved_revision": None,
            "segmentation_id": None,
            "auto_segmentation_id": None,
            "category": str(category).strip(),
            "label": str(label).strip(),
            "bbox": None,
            "box_prompt": None,
            "detection_box": None,
            "positive_points": [],
            "negative_points": [],
            "predicted_iou": None,
            "quality_scores": [],
            "mask_area_px": None,
            "mask_path": None,
            "raw_mask_sha256": None,
            "source": "interactive_points",
            "run_id": None,
            "prediction_ordinal": None,
            "prediction_id": None,
            "detection_confidence": None,
            "width": None,
            "height": None,
            "confirmed": False,
            "status": "draft",
            "human_edited": True,
            "human_mask_path": None,
            "human_mask_sha256": None,
            "crops": {},
            "note": "",
            "active": True,
            "saved": False,
        }

    def work_from_segment(
        self,
        segment: Mapping[str, Any],
        *,
        mask_id: str | None = None,
        confirmed: bool = False,
        auto_segmentation_id: str | None = None,
    ) -> dict[str, Any]:
        """把一次 SAM 分割结果转为新的工作区掩码项（尚未保存人工版本）。"""

        source = segment["source"]
        bbox = segment.get("detection_box") or segment.get("mask_bbox") or segment.get("box_prompt")
        return {
            "mask_id": mask_id or f"mask-{uuid.uuid4().hex[:12]}",
            "revision_number": None,
            "saved_revision": None,
            "segmentation_id": segment["segmentation_id"],
            "auto_segmentation_id": auto_segmentation_id or (segment["segmentation_id"] if source == "auto_box" else None),
            "category": segment["category"],
            "label": segment["label"],
            "bbox": list(bbox),
            "box_prompt": segment.get("box_prompt"),
            "detection_box": segment.get("detection_box"),
            "positive_points": [list(p) for p in segment.get("positive_points") or []],
            "negative_points": [list(p) for p in segment.get("negative_points") or []],
            "predicted_iou": segment.get("predicted_iou"),
            "quality_scores": list(segment.get("quality_scores") or []),
            "mask_area_px": int(segment.get("mask_area_px") or 0),
            "mask_path": segment["raw_mask_path"],
            "raw_mask_sha256": segment["raw_mask_sha256"],
            "source": source,
            "run_id": segment.get("run_id"),
            "prediction_ordinal": segment.get("prediction_ordinal"),
            "prediction_id": segment.get("prediction_id"),
            "detection_confidence": segment.get("detection_confidence"),
            "width": segment.get("width"),
            "height": segment.get("height"),
            "confirmed": bool(confirmed),
            "status": "confirmed" if confirmed else "draft",
            "human_edited": source != "auto_box",
            "human_mask_path": None,
            "human_mask_sha256": None,
            "crops": {},
            "note": "",
            "active": True,
            "saved": False,
        }

    # --------------------------------------------------------------- saving
    @staticmethod
    def _revision_signature(work: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "segmentation_id": work.get("segmentation_id"),
            "auto_segmentation_id": work.get("auto_segmentation_id"),
            "category": work.get("category"),
            "label": work.get("label"),
            "box": [round(float(v), 6) for v in (work.get("bbox") or [0, 0, 0, 0])],
            "confirmed": bool(work.get("confirmed")),
            "active": bool(work.get("active", True)),
        }

    def _latest_signature(self, work: Mapping[str, Any]) -> dict[str, Any]:
        return self._revision_signature(work)

    def save_mask_work(self, image_key: str, masks: Sequence[Mapping[str, Any]], *, note: str = "") -> dict[str, Any]:
        """保存当前掩码工作区：新增/修改/确认/移除均追加新版本与历史，不覆盖旧版本与原始预测。"""

        image = self.lab.get_image(image_key)
        latest_saved = {rev["mask_id"]: rev for rev in self.store.latest_mask_revisions(image_key, active_only=True)}
        active_ids: set[str] = set()
        revisions_out: list[dict[str, Any]] = []
        skipped = 0
        deactivated = 0
        note_clean = note.strip()

        for work in masks:
            if not work.get("active", True):
                continue
            mask_id = str(work.get("mask_id") or "").strip()
            if not mask_id or mask_id in active_ids:
                raise ValueError("掩码工作区存在空或重复的 mask_id")
            active_ids.add(mask_id)
            segmentation_id = str(work.get("segmentation_id") or "")
            segment = self.store.get_segmentation(segmentation_id)
            if segment is None:
                raise ValueError(f"掩码 {mask_id} 没有已保存的 SAM 分割记录，无法保存")
            if segment["image_key"] != image_key or segment["image_sha256"] != image.sha256:
                raise ValueError(f"掩码 {mask_id} 的分割记录不属于当前图片内容")
            category = str(work.get("category") or "").strip()
            label = str(work.get("label") or "").strip()
            if not category or not label:
                raise ValueError(f"掩码 {mask_id} 的类别代码/中文名称不能为空")
            raw_box = work.get("bbox")
            if raw_box is None:
                raw_box = segment.get("detection_box") or segment.get("mask_bbox") or segment.get("box_prompt")
            box = normalize_box(raw_box)
            confirmed = bool(work.get("confirmed"))
            auto_seg_id = work.get("auto_segmentation_id")
            signature = {
                "segmentation_id": segmentation_id,
                "auto_segmentation_id": auto_seg_id,
                "category": category,
                "label": label,
                "box": box,
                "confirmed": confirmed,
                "active": True,
            }
            previous = latest_saved.get(mask_id)
            if previous is not None:
                prev_sig = {
                    "segmentation_id": previous["segmentation_id"],
                    "auto_segmentation_id": previous.get("auto_segmentation_id"),
                    "category": previous["category"],
                    "label": previous["label"],
                    "box": [round(float(v), 6) for v in previous["box"]],
                    "confirmed": previous["status"] == "confirmed",
                    "active": bool(previous["active"]),
                }
                if prev_sig == signature:
                    skipped += 1
                    continue
            else:
                prev_sig = None

            revision_id = uuid.uuid4().hex
            raw_mask_file = self.data_dir / segment["raw_mask_path"]
            if not raw_mask_file.is_file():
                raise FileNotFoundError(f"原始分割掩码文件缺失：{raw_mask_file}")
            human_rel = f"masks/human/{image.sha256[:12]}/{mask_id}/{revision_id}.png"
            human_path = self.data_dir / human_rel
            human_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw_mask_file, human_path)
            human_sha = sha256_file(human_path)

            # 三类裁剪基于原始分辨率原图与掩码；裁剪框优先原始 DINO 检测框，否则掩码/提示框。
            mask_bool = load_mask(raw_mask_file)
            rgb = load_oriented_rgb(image.path)
            crop_box = segment.get("detection_box") or segment.get("mask_bbox") or box
            crop_set = build_crop_set(rgb, mask_bool, crop_box, context_margin=CONTEXT_MARGIN_DEFAULT)
            crop_base = f"crops/{image.sha256[:12]}/{mask_id}/{revision_id}"
            crops_dir = self.data_dir / Path(crop_base).parent
            crops_dir.mkdir(parents=True, exist_ok=True)
            crops_meta: dict[str, Any] = {
                "base": crop_base,
                "source_box": [round(float(v), 6) for v in normalize_box(crop_box)],
                "context_margin": CONTEXT_MARGIN_DEFAULT,
                "resolution": "original_exif_oriented",
                "files": {},
                "sizes": {},
            }
            for kind in ("tight", "context", "cutout"):
                image_obj: Image.Image = crop_set[kind]["image"]
                suffix = "_transparent.png" if kind == "cutout" else f"_{kind}.png"
                rel = f"{crop_base}{suffix}"
                path = self.data_dir / rel
                if kind == "cutout":
                    image_obj.save(path, format="PNG")
                else:
                    image_obj.save(path, format="PNG")
                crops_meta["files"][kind] = rel
                crops_meta["sizes"][kind] = list(image_obj.size)
                crops_meta.setdefault("pixel_boxes", {})[kind] = list(crop_set[kind]["pixel_box"])
            crops_meta["sizes"]["mask"] = [image.width, image.height]

            if previous is None:
                action = "confirm_mask" if confirmed else "create_mask_revision"
            elif previous["segmentation_id"] != segmentation_id:
                action = "refine_mask"
            elif previous["category"] != category or previous["label"] != label:
                action = "update_mask_class"
            elif confirmed and previous["status"] != "confirmed":
                action = "confirm_mask"
            elif not confirmed and previous["status"] == "confirmed":
                action = "unconfirm_mask"
            else:
                action = "update_mask_revision"
            latest_any = self.store.get_latest_mask_revision(mask_id)
            next_number = 1 if latest_any is None else int(latest_any["revision_number"]) + 1
            human_edited = bool(
                segment["source"] != "auto_box"
                or category != segment["category"]
                or label != segment["label"]
            )
            after = {
                **signature,
                "revision_number": next_number,
                "status": "confirmed" if confirmed else "draft",
                "human_edited": human_edited,
                "mask_area_px": segment["mask_area_px"],
                "predicted_iou": segment.get("predicted_iou"),
            }
            revision = self.store.save_mask_revision(
                revision_id=revision_id,
                mask_id=mask_id,
                image_key=image_key,
                segmentation_id=segmentation_id,
                auto_segmentation_id=auto_seg_id,
                category=category,
                label=label,
                box=box,
                status="confirmed" if confirmed else "draft",
                active=True,
                human_edited=human_edited,
                human_mask_path=human_rel,
                human_mask_sha256=human_sha,
                crops=crops_meta,
                note=note_clean,
                action=action,
                before=prev_sig,
                after=after,
            )
            revisions_out.append(revision)

        # 工作区不再包含的已保存 active 掩码：追加 tombstone 版本，不删除历史。
        for mask_id, previous in latest_saved.items():
            if mask_id in active_ids:
                continue
            latest_any = self.store.get_latest_mask_revision(mask_id)
            if latest_any is None or not latest_any["active"]:
                continue
            before = {
                "segmentation_id": previous["segmentation_id"],
                "auto_segmentation_id": previous.get("auto_segmentation_id"),
                "category": previous["category"],
                "label": previous["label"],
                "box": [round(float(v), 6) for v in previous["box"]],
                "confirmed": previous["status"] == "confirmed",
                "active": True,
            }
            revision = self.store.save_mask_revision(
                mask_id=mask_id,
                image_key=image_key,
                segmentation_id=previous["segmentation_id"],
                auto_segmentation_id=previous.get("auto_segmentation_id"),
                category=previous["category"],
                label=previous["label"],
                box=previous["box"],
                status="draft",
                active=False,
                human_edited=bool(previous["human_edited"]),
                human_mask_path=previous["human_mask_path"],
                human_mask_sha256=previous["human_mask_sha256"],
                crops=previous.get("crops") or {},
                note=note_clean,
                action="deactivate_mask",
                before=before,
                after={**before, "active": False},
            )
            revisions_out.append(revision)
            deactivated += 1

        return {
            "saved": len(revisions_out) - deactivated,
            "deactivated": deactivated,
            "skipped": skipped,
            "revisions": revisions_out,
        }

    # -------------------------------------------------------- live crops/export
    def _mask_and_image_for_work(self, image_key: str, work: Mapping[str, Any]) -> tuple[DatasetImage, Image.Image, np.ndarray, list[float]]:
        image = self.lab.get_image(image_key)
        segment = self.store.get_segmentation(str(work.get("segmentation_id") or ""))
        if segment is None:
            raise ValueError("工作掩码没有模型分割记录")
        mask_path = self.data_dir / segment["raw_mask_path"]
        mask = load_mask(mask_path)
        rgb = load_oriented_rgb(image.path)
        box = segment.get("detection_box") or segment.get("mask_bbox") or work.get("bbox") or segment.get("box_prompt")
        return image, rgb, mask, normalize_box(box)

    def render_work_crops(self, image_key: str, work: Mapping[str, Any]) -> dict[str, Any]:
        """实时生成当前工作掩码的三类裁剪（原始分辨率 PIL 图像 + PNG 字节）。"""

        _image, rgb, mask, box = self._mask_and_image_for_work(image_key, work)
        crops = build_crop_set(rgb, mask, box, context_margin=CONTEXT_MARGIN_DEFAULT)
        result: dict[str, Any] = {}
        for kind in ("tight", "context", "cutout"):
            image_obj: Image.Image = crops[kind]["image"]
            buffer = io.BytesIO()
            image_obj.save(buffer, format="PNG")
            result[kind] = {
                "image": image_obj,
                "png": buffer.getvalue(),
                "size": list(image_obj.size),
                "pixel_box": list(crops[kind]["pixel_box"]),
            }
        result["context"]["margin"] = CONTEXT_MARGIN_DEFAULT
        result["mask_bbox"] = mask_bbox_normalized(mask)
        result["source_box"] = normalize_box(box)
        return result

    def render_work_mask_overlays(
        self, work: Mapping[str, Any], preview_size: tuple[int, int], color: str
    ) -> tuple[bytes, bytes]:
        from chronospace.vision_lab.masks import render_mask_overlays  # local import keeps top light

        path = self.data_dir / str(work.get("mask_path") or "")
        if not path.is_file():
            raise FileNotFoundError(f"掩码文件不存在：{path}")
        mask = load_mask(path)
        return render_mask_overlays(mask, color, preview_size)

    def mask_bbox_for_work(self, work: Mapping[str, Any]) -> list[float]:
        path = self.data_dir / str(work.get("mask_path") or "")
        if not path.is_file():
            return normalize_box(work.get("bbox") or [0.0, 0.0, 0.01, 0.01])
        return mask_bbox_normalized(load_mask(path))

    def list_recognition_objects(
        self, image_key: str | None = None, *, only_confirmed: bool = True
    ) -> list[dict[str, Any]]:
        """预留的后续视觉特征提取 / 多模态二次识别接口（本阶段不调用任何多模态模型）。

        返回稳定、可序列化的物体记录：每个对象对应最新 active 掩码版本，带原图 SHA-256、
        标准化类别代码、透明抠图/裁剪/掩码相对路径、检测分数、分割质量预测分数与人工确认状态。
        下游特征提取或身份关联可按 ``object_id`` 与 ``image_sha256`` 读取本机文件并关联原始照片。
        """

        images = {image.image_key: image for image in self.lab.list_images()}
        revisions = self.store.latest_mask_revisions(image_key, active_only=True)
        records: list[dict[str, Any]] = []
        for revision in revisions:
            if only_confirmed and revision["status"] != "confirmed":
                continue
            image = images.get(revision["image_key"])
            segment = self.store.get_segmentation(revision["segmentation_id"])
            if image is None or segment is None:
                continue
            crops = revision.get("crops") or {}
            files = crops.get("files") or {}
            record = {
                "schema_version": 1,
                "object_id": revision["mask_id"],
                "revision_id": revision["revision_id"],
                "revision_number": revision["revision_number"],
                "image_key": revision["image_key"],
                "image_sha256": image.sha256,
                "is_demo": bool(image.is_demo),
                "category": revision["category"],
                "label": revision["label"],
                "human_confirmed": revision["status"] == "confirmed",
                "human_edited": bool(revision["human_edited"]),
                "detection_confidence": segment.get("detection_confidence"),
                "predicted_iou": segment.get("predicted_iou"),
                "segmentation_id": revision["segmentation_id"],
                "auto_segmentation_id": revision.get("auto_segmentation_id"),
                "source": segment["source"],
                "run_id": segment.get("run_id"),
                "prediction_ordinal": segment.get("prediction_ordinal"),
                "mask_bbox": segment.get("mask_bbox"),
                "raw_model_mask_path": segment["raw_mask_path"],
                "human_mask_path": revision["human_mask_path"],
                "tight_crop_path": files.get("tight"),
                "context_crop_path": files.get("context"),
                "cutout_rgba_path": files.get("cutout"),
                "prompt": {
                    "positive_points": segment.get("positive_points") or [],
                    "negative_points": segment.get("negative_points") or [],
                    "box_prompt": segment.get("box_prompt"),
                },
                "modality": "rgb",
                "model": self.model_info(),
                "note": revision.get("note", ""),
            }
            records.append(record)
        return records

    def build_export_zip(self, image_key: str | None = None) -> tuple[bytes, int]:
        """打包已保存的 active 掩码、人工确认/修正掩码、三类裁剪和 manifest.json。"""

        revisions = self.store.latest_mask_revisions(image_key, active_only=True)
        if not revisions:
            raise ValueError("没有已保存的分割掩码可导出")
        images = {image.image_key: image for image in self.lab.list_images()}
        buffer = io.BytesIO()
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "task": "Task004-segmentation-crops",
            # 使用数据版本时间而不是当前时刻，保证同一版本重复构建的 ZIP 字节完全一致，
            # 这样 Streamlit 的下载按钮在脚本重跑时仍引用同一媒体文件。
            "latest_revision_at_utc": max(revision["created_at"] for revision in revisions),
            "model": self.model_info(),
            "note": "原始模型掩码、人工版本掩码、裁剪图与提示均来自独立实验库；未包含原始照片。",
            "masks": [],
        }
        count = 0
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            used_names: set[str] = set()
            for revision in revisions:
                image = images.get(revision["image_key"])
                if image is None:
                    continue
                segment = self.store.get_segmentation(revision["segmentation_id"])
                if segment is None:
                    continue
                base_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(image.image_key).stem)[:60]
                folder = f"{base_name}/{revision['mask_id']}"
                if folder in used_names:
                    folder = f"{folder}_{revision['revision_id'][:6]}"
                used_names.add(folder)
                entries: dict[str, str] = {}
                file_specs = [
                    ("raw_model_mask", segment["raw_mask_path"]),
                    ("human_mask", revision["human_mask_path"]),
                    ("tight", (revision.get("crops") or {}).get("files", {}).get("tight")),
                    ("context", (revision.get("crops") or {}).get("files", {}).get("context")),
                    ("cutout", (revision.get("crops") or {}).get("files", {}).get("cutout")),
                ]
                for kind, rel in file_specs:
                    if not rel:
                        continue
                    source = self.data_dir / rel
                    if not source.is_file():
                        continue
                    arcname = f"{folder}/{kind}.png"
                    archive.write(source, arcname)
                    entries[kind] = arcname
                record = {
                    "image_key": revision["image_key"],
                    "image_sha256": image.sha256,
                    "is_demo": image.is_demo,
                    "mask_id": revision["mask_id"],
                    "revision_number": revision["revision_number"],
                    "revision_id": revision["revision_id"],
                    "status": revision["status"],
                    "human_confirmed": revision["status"] == "confirmed",
                    "human_edited": bool(revision["human_edited"]),
                    "category": revision["category"],
                    "label": revision["label"],
                    "box": revision["box"],
                    "segmentation_id": revision["segmentation_id"],
                    "auto_segmentation_id": revision.get("auto_segmentation_id"),
                    "source": segment["source"],
                    "run_id": segment.get("run_id"),
                    "prediction_ordinal": segment.get("prediction_ordinal"),
                    "detection_confidence": segment.get("detection_confidence"),
                    "predicted_iou": segment.get("predicted_iou"),
                    "quality_scores": segment.get("quality_scores"),
                    "mask_area_px": segment.get("mask_area_px"),
                    "positive_points": segment.get("positive_points"),
                    "negative_points": segment.get("negative_points"),
                    "box_prompt": segment.get("box_prompt"),
                    "human_mask_sha256": revision["human_mask_sha256"],
                    "raw_mask_sha256": segment["raw_mask_sha256"],
                    "crop_sizes": (revision.get("crops") or {}).get("sizes", {}),
                    "files": entries,
                    "note": revision.get("note", ""),
                }
                manifest["masks"].append(record)
                count += 1
            manifest_info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
            manifest_info.compress_type = zipfile.ZIP_DEFLATED
            manifest_info.external_attr = 0o644 << 16
            archive.writestr(manifest_info, json.dumps(manifest, ensure_ascii=False, indent=2))
        return buffer.getvalue(), count
