"""视觉实验服务：数据集扫描、模型推理（只加载一次）、词表、标注与评测编排。

本模块顶层不导入 torch / transformers，便于纯逻辑测试；只有真正调用
``run_inference`` / ``run_batch`` 时才在独立视觉环境中加载本地 Grounding DINO。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from PIL import Image, ImageOps

from chronospace.domain.observation import MIN_BOX_SIDE
from chronospace.vision.provenance import PROJECT_ROOT, is_demo_image_path, sha256_file
from chronospace.vision.runtime import (
    DEFAULT_MODEL_DIR,
    MODEL_REPO_ID,
    MODEL_REVISION,
    package_version,
    read_manifest,
    resolve_model_dir,
)
from chronospace.vision.taxonomy import EXTENDED_TARGET_CLASSES
from chronospace.vision_lab.evaluation import evaluate_confirmed_annotations
from chronospace.vision_lab.storage import ExperimentStore, utc_now
from chronospace.vision_lab.vocabulary import (
    VocabularySpec,
    VocabularyValidationError,
    builtin_vocabularies,
    builtin_vocabulary,
    make_vocabulary_spec,
    parse_editor_rows,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_PARAMS: dict[str, Any] = {
    "box_threshold": 0.30,
    "text_threshold": 0.25,
    "nms_enabled": True,
    "nms_iou_threshold": 0.45,
    "max_detections": 50,
}


@dataclass(frozen=True)
class DatasetImage:
    image_key: str
    name: str
    path: Path
    sha256: str
    width: int
    height: int
    is_demo: bool

    def to_store(self) -> dict[str, Any]:
        return {
            "image_key": self.image_key,
            "name": self.name,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "is_demo": self.is_demo,
        }


def normalize_inference_params(
    *,
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    nms_enabled: bool = True,
    nms_iou_threshold: float = 0.45,
    max_detections: int = 50,
) -> dict[str, Any]:
    def _threshold(name: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} 必须为 0 到 1 的数值")
        numeric = float(value)
        if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
            raise ValueError(f"{name} 必须为 0 到 1 的数值")
        return numeric

    box = _threshold("检测框阈值", box_threshold)
    text = _threshold("文本阈值", text_threshold)
    enabled = bool(nms_enabled)
    nms_value: float | None = None
    if enabled:
        if isinstance(nms_iou_threshold, bool) or not isinstance(nms_iou_threshold, (int, float)):
            raise ValueError("NMS IoU 阈值必须为数值")
        nms_value = float(nms_iou_threshold)
        if not math.isfinite(nms_value) or not (0.0 < nms_value <= 1.0):
            raise ValueError("NMS IoU 阈值必须在 (0, 1] 之间")
    if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 1:
        raise ValueError("最大检测数必须为正整数")
    return {
        "box_threshold": box,
        "text_threshold": text,
        "nms_enabled": enabled,
        "nms_iou_threshold": nms_value,
        "max_detections": max_detections,
    }


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def normalize_annotation_boxes(boxes: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """规范化人工标注框，校验字段并保证坐标在 [0,1]、非退化、编号唯一。"""

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, box in enumerate(boxes, start=1):
        if not isinstance(box, Mapping):
            raise ValueError(f"第 {index} 个标注框格式无效")
        box_id = str(box.get("id") or "").strip() or f"box-{uuid.uuid4().hex[:10]}"
        if box_id in seen_ids:
            box_id = f"{box_id}-{uuid.uuid4().hex[:4]}"
        seen_ids.add(box_id)
        category = str(box.get("category") or "").strip()
        label = str(box.get("label") or "").strip()
        if not category or not label:
            raise ValueError(f"第 {index} 个标注框的类别代码与名称不能为空")
        raw_bbox = box.get("bounding_box")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            raise ValueError(f"第 {index} 个标注框的坐标必须为 4 个数")
        try:
            x1, y1, x2, y2 = (float(v) for v in raw_bbox)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第 {index} 个标注框坐标必须为数值") from exc
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise ValueError(f"第 {index} 个标注框坐标必须为有限数值")
        x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in (x1, y1, x2, y2))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        if x2 - x1 < MIN_BOX_SIDE or y2 - y1 < MIN_BOX_SIDE:
            raise ValueError(f"第 {index} 个标注框过小或退化（宽高至少 {MIN_BOX_SIDE}）")
        confidence = box.get("confidence")
        if confidence is not None:
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise ValueError(f"第 {index} 个标注框置信度必须为数值或空")
            confidence = float(confidence)
            if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
                raise ValueError(f"第 {index} 个标注框置信度必须在 0 到 1 之间")
        source = str(box.get("source") or "manual")
        if source not in {"model", "manual"}:
            source = "manual"
        attributes = box.get("attributes")
        if not isinstance(attributes, Mapping):
            attributes = {}
        normalized.append(
            {
                "id": box_id,
                "category": category,
                "label": label,
                "bounding_box": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
                "confidence": confidence,
                "source": source,
                "attributes": dict(attributes),
            }
        )
    return normalized


class LabService:
    """本地视觉实验业务服务（每个进程/实验数据目录使用一个实例）。"""

    def __init__(
        self,
        *,
        dataset_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        model_dir: str | Path | None = None,
        device: str = "auto",
        detector_factory: Callable[..., Any] | None = None,
        warmup: bool = True,
    ) -> None:
        self.dataset_dir = Path(dataset_dir or PROJECT_ROOT / "experiments" / "datasets" / "desktop").expanduser().resolve()
        self.data_dir = Path(data_dir or PROJECT_ROOT / "experiments" / "vision_lab").expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = ExperimentStore(self.data_dir / "lab.sqlite")
        self.model_dir = resolve_model_dir(model_dir)
        self.device = device
        self._detector_factory = detector_factory
        self._warmup_enabled = warmup
        self._lock = threading.RLock()
        self._detector: Any | None = None
        self.model_load_count = 0
        self.model_load_ms_total = 0.0
        self.last_warmup_ms: float | None = None
        self._image_cache: dict[tuple[str, int, int], DatasetImage] = {}
        self._manifest = read_manifest(self.model_dir)

    # ------------------------------------------------------------------ images
    def _scan_image(self, path: Path) -> DatasetImage:
        stat = path.stat()
        cache_key = (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
        cached = self._image_cache.get(cache_key)
        if cached is not None:
            return cached
        digest = sha256_file(path)
        with Image.open(path) as opened:
            oriented = ImageOps.exif_transpose(opened)
            width, height = oriented.size
        image_key = path.relative_to(self.dataset_dir).as_posix()
        image = DatasetImage(
            image_key=image_key,
            name=path.name,
            path=path.resolve(),
            sha256=digest,
            width=int(width),
            height=int(height),
            is_demo=is_demo_image_path(path, image_sha256=digest, project_root=PROJECT_ROOT),
        )
        self._image_cache[cache_key] = image
        return image

    def list_images(self, *, sync: bool = True) -> list[DatasetImage]:
        if not self.dataset_dir.is_dir():
            return []
        paths = sorted(
            (
                path
                for path in self.dataset_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith(".")
            ),
            key=lambda item: item.relative_to(self.dataset_dir).as_posix().casefold(),
        )
        images: list[DatasetImage] = []
        for path in paths:
            try:
                image = self._scan_image(path)
            except (OSError, ValueError):
                continue
            images.append(image)
            if sync:
                self.store.upsert_image(image.to_store())
        return images

    def get_image(self, image_key: str) -> DatasetImage:
        for image in self.list_images():
            if image.image_key == image_key:
                return image
        raise KeyError(f"图片不存在或已从数据集移出：{image_key}")

    # -------------------------------------------------------------- vocabularies
    def list_vocabularies(self) -> list[VocabularySpec]:
        specs = list(builtin_vocabularies())
        for item in self.store.list_custom_vocabularies():
            try:
                entries = parse_editor_rows(item["rows"])
                specs.append(make_vocabulary_spec(item["id"], item["name"], entries))
            except VocabularyValidationError:
                continue
        return specs

    def get_vocabulary(self, vocab_id: str) -> VocabularySpec:
        builtin = builtin_vocabulary(vocab_id)
        if builtin is not None:
            return builtin
        for spec in self.list_vocabularies():
            if spec.vocab_id == vocab_id:
                return spec
        raise KeyError(f"识别词表不存在：{vocab_id}")

    def save_custom_vocabulary(
        self,
        name: str,
        rows: Iterable[Mapping[str, object]],
        *,
        vocab_id: str | None = None,
    ) -> VocabularySpec:
        name_clean = name.strip()
        if not name_clean or len(name_clean) > 80:
            raise VocabularyValidationError(["自定义词表名称需为 1–80 个字符"])
        entries = parse_editor_rows(rows)
        storage_rows = [{"category": e.category, "label": e.label, "prompt": e.prompt} for e in entries]
        if vocab_id is not None:
            self.store.update_vocabulary(vocab_id, name_clean, storage_rows)
            return make_vocabulary_spec(vocab_id, name_clean, entries)
        created = self.store.create_vocabulary(name_clean, storage_rows)
        return make_vocabulary_spec(created["id"], name_clean, entries)

    def delete_custom_vocabulary(self, vocab_id: str) -> None:
        if vocab_id in {"original", "extended"}:
            raise ValueError("内置词表不可删除")
        self.store.delete_vocabulary(vocab_id)

    # ------------------------------------------------------------------ model
    @property
    def manifest(self) -> dict[str, Any] | None:
        return self._manifest

    def model_info(self) -> dict[str, Any]:
        manifest = self._manifest or {}
        files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
        weights = files.get("model.safetensors") if isinstance(files, dict) else None
        weights_sha = weights.get("sha256") if isinstance(weights, dict) else None
        return {
            "repo_id": manifest.get("repo_id") or MODEL_REPO_ID,
            "revision": manifest.get("revision") or MODEL_REVISION,
            "weights_sha256": weights_sha,
            "license": manifest.get("license") or "Apache-2.0",
            "algorithm": "grounding-dino-tiny-local-v1",
            "local_dir": str(self.model_dir),
        }

    def _load_detector(self) -> Any:
        if self._detector is not None:
            return self._detector
        if self._detector_factory is None:
            from chronospace.vision.detector import GroundingDinoDetector  # 延迟导入 torch

            factory = GroundingDinoDetector
        else:
            factory = self._detector_factory
        started = time.perf_counter()
        detector = factory(
            self.model_dir,
            device=self.device,
            box_threshold=DEFAULT_PARAMS["box_threshold"],
            text_threshold=DEFAULT_PARAMS["text_threshold"],
            nms_iou_threshold=DEFAULT_PARAMS["nms_iou_threshold"],
            max_detections=300,
            target_classes=EXTENDED_TARGET_CLASSES,
        )
        self.model_load_ms_total += (time.perf_counter() - started) * 1000.0
        self.model_load_count += 1
        if self._warmup_enabled:
            started = time.perf_counter()
            try:
                detector.detect_image(
                    Image.new("RGB", (256, 256), (127, 127, 127)),
                    box_threshold=0.95,
                    text_threshold=0.95,
                    nms_iou_threshold=None,
                )
            except Exception:
                # 预热只用于触发算子初始化，不能影响真实推理结果的正确性判断。
                pass
            self.last_warmup_ms = (time.perf_counter() - started) * 1000.0
        self._detector = detector
        return detector

    def _config_core(
        self,
        vocabulary: VocabularySpec,
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        model_info = self.model_info()
        return {
            "algorithm": model_info["algorithm"],
            "model_repo_id": model_info["repo_id"],
            "model_revision": model_info["revision"],
            "model_weights_sha256": model_info["weights_sha256"],
            "vocabulary": vocabulary.to_rows(),
            "box_threshold": params["box_threshold"],
            "text_threshold": params["text_threshold"],
            "nms_enabled": params["nms_enabled"],
            "nms_iou_threshold": params["nms_iou_threshold"],
            "max_detections": params["max_detections"],
        }

    def _config_identity(
        self, vocabulary: VocabularySpec, params: Mapping[str, Any]
    ) -> tuple[str, str, dict[str, Any]]:
        core = self._config_core(vocabulary, params)
        canonical = json.dumps(core, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        config_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        nms_label = (
            f"NMS {params['nms_iou_threshold']:.2f}" if params["nms_enabled"] else "NMS 关闭"
        )
        config_name = (
            f"{vocabulary.name} · box {params['box_threshold']:.2f} / "
            f"text {params['text_threshold']:.2f} · {nms_label}"
        )
        return config_id, config_name, {**core, "config_id": config_id}

    @staticmethod
    def _run_predictions(outcome: Any) -> list[dict[str, Any]]:
        raw_candidates = list(getattr(outcome, "raw_candidates", ()) or ())
        nms_kept = list(getattr(outcome, "nms_kept", ()) or ())
        nms_included = list(getattr(outcome, "nms_included", ()) or ())
        nms_suppressed_by = list(getattr(outcome, "nms_suppressed_by", ()) or ())
        nms_iou = list(getattr(outcome, "nms_iou", ()) or ())
        if not raw_candidates:
            raw_candidates = list(getattr(outcome, "detections", ()) or ())
            nms_kept = [True] * len(raw_candidates)
            nms_included = [True] * len(raw_candidates)
            nms_suppressed_by = [None] * len(raw_candidates)
            nms_iou = [None] * len(raw_candidates)
        rows: list[dict[str, Any]] = []
        for index, candidate in enumerate(raw_candidates):
            attributes = dict(getattr(candidate, "attributes", {}) or {})
            rows.append(
                {
                    "ordinal": index,
                    "category": candidate.category,
                    "label": candidate.label,
                    "raw_label": str(attributes.get("raw_label", "")),
                    "bounding_box": [float(v) for v in candidate.bounding_box],
                    "confidence": float(candidate.confidence),
                    "nms_kept": bool(nms_kept[index]) if index < len(nms_kept) else True,
                    "included_in_final": bool(nms_included[index]) if index < len(nms_included) else True,
                    "suppressed_by_ordinal": nms_suppressed_by[index] if index < len(nms_suppressed_by) else None,
                    "nms_iou": nms_iou[index] if index < len(nms_iou) else None,
                    "attributes": attributes,
                }
            )
        return rows

    def _read_rgb(self, image: DatasetImage) -> Image.Image:
        with Image.open(image.path) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")

    def run_inference(
        self,
        image_key: str,
        vocabulary: VocabularySpec | str,
        *,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        nms_enabled: bool = True,
        nms_iou_threshold: float = 0.45,
        max_detections: int = 50,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        image = self.get_image(image_key)
        vocab = self.get_vocabulary(vocabulary) if isinstance(vocabulary, str) else vocabulary
        params = normalize_inference_params(
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            nms_enabled=nms_enabled,
            nms_iou_threshold=nms_iou_threshold,
            max_detections=max_detections,
        )
        config_id, config_name, config = self._config_identity(vocab, params)
        rgb = self._read_rgb(image)
        with self._lock:
            detector = self._load_detector()
            if hasattr(detector, "max_detections"):
                detector.max_detections = params["max_detections"]
            detector.set_vocabulary(vocab.to_targets())
            use_cuda = str(getattr(detector, "device", "")).startswith("cuda")
            torch_module: Any | None = None
            if use_cuda:
                import torch as torch_module  # noqa: PLC0415

                torch_module.cuda.synchronize()
                torch_module.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            outcome = detector.detect_image(
                rgb,
                box_threshold=params["box_threshold"],
                text_threshold=params["text_threshold"],
                nms_iou_threshold=params["nms_iou_threshold"],
            )
            if use_cuda and torch_module is not None:
                torch_module.cuda.synchronize()
            inference_ms = (time.perf_counter() - started) * 1000.0
            memory: dict[str, Any] = {
                "cuda_active": use_cuda,
                "peak_allocated_mib": None,
                "peak_reserved_mib": None,
                "note": "CPU 模式不产生 CUDA 显存统计。" if not use_cuda else "",
            }
            if use_cuda and torch_module is not None:
                allocated = int(torch_module.cuda.max_memory_allocated())
                reserved = int(torch_module.cuda.max_memory_reserved())
                memory.update(
                    {
                        "peak_allocated_bytes": allocated,
                        "peak_reserved_bytes": reserved,
                        "peak_allocated_mib": round(allocated / 1024**2, 3),
                        "peak_reserved_mib": round(reserved / 1024**2, 3),
                        "scope": "PyTorch CUDA allocator，自模型加载完成后、当前图片推理前 reset_peak_memory_stats；含模型权重与本次推理激活。",
                    }
                )
            raw_predictions = self._run_predictions(outcome)
            device_actual = getattr(detector, "device", self.device)
            actual_torch_version = getattr(torch_module, "__version__", None) if torch_module is not None else None

        run_id = uuid.uuid4().hex[:16]
        now = utc_now()
        record: dict[str, Any] = {
            "run_id": run_id,
            "batch_id": batch_id,
            "image_key": image.image_key,
            "image_sha256": image.sha256,
            "is_demo": image.is_demo,
            "config_id": config_id,
            "config_name": config_name,
            "vocabulary_name": vocab.name,
            "config": config,
            "vocabulary": vocab.to_rows(),
            "model": self.model_info(),
            "diagnostics": {
                "raw_prediction_count": int(outcome.raw_prediction_count),
                "mapped_candidate_count": len(raw_predictions),
                "nms_suppressed_count": int(getattr(outcome, "nms_suppressed_count", 0)),
                "final_detection_count": sum(1 for p in raw_predictions if p["included_in_final"]),
                "unmapped_labels": list(outcome.unmapped_labels),
                "skipped_unmapped": int(outcome.skipped_unmapped),
                "skipped_invalid": int(outcome.skipped_invalid),
                "truncated": int(outcome.truncated),
                "box_threshold": params["box_threshold"],
                "text_threshold": params["text_threshold"],
                "nms_iou_threshold": getattr(outcome, "nms_iou_threshold", params["nms_iou_threshold"]),
                "image_width": image.width,
                "image_height": image.height,
            },
            "timing": {
                "inference_ms": round(inference_ms, 3),
                "model_load_ms_cumulative": round(self.model_load_ms_total, 3),
                "model_load_count": self.model_load_count,
                "warmup_ms": None if self.last_warmup_ms is None else round(self.last_warmup_ms, 3),
                "definition": "单张端到端推理：RGB/EXIF 预处理 + 前向 + 阈值映射 + NMS；GPU 计时前后 synchronize。首次调用前已进行预热，模型权重加载单独记录。",
            },
            "memory": memory,
            "software": {
                "python": self._python_version(),
                "torch": actual_torch_version or self._deferred_torch_version(),
                "transformers": package_version("transformers"),
                "algorithm": "grounding-dino-tiny-local-v1",
            },
            "created_at": now,
            "raw_predictions": raw_predictions,
            "device_actual": device_actual,
        }
        self.store.insert_run(record, raw_predictions)
        saved = self.store.get_run(run_id)
        if saved is None:  # pragma: no cover
            raise RuntimeError("推理运行写入实验库后无法读回")
        saved["vocabulary"] = vocab.to_rows()
        return saved

    @staticmethod
    def _python_version() -> str:
        import platform

        return platform.python_version()

    def _deferred_torch_version(self) -> str | None:
        # 非 CUDA 真实推理时 torch 已经从视觉环境导入；此处只做安全读取。
        try:
            import torch

            return str(torch.__version__)
        except Exception:
            return None

    def run_batch(
        self,
        image_keys: Sequence[str] | None = None,
        vocabulary: VocabularySpec | str = "original",
        *,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        nms_enabled: bool = True,
        nms_iou_threshold: float = 0.45,
        max_detections: int = 50,
    ) -> dict[str, Any]:
        images = self.list_images()
        if image_keys is None:
            keys = [image.image_key for image in images]
        else:
            keys = list(image_keys)
        batch_id = uuid.uuid4().hex[:12]
        runs: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for key in keys:
            try:
                run = self.run_inference(
                    key,
                    vocabulary,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                    nms_enabled=nms_enabled,
                    nms_iou_threshold=nms_iou_threshold,
                    max_detections=max_detections,
                    batch_id=batch_id,
                )
                runs.append(run)
            except Exception as exc:
                errors.append({"image_key": key, "error": f"{type(exc).__name__}: {exc}"})
        return {"batch_id": batch_id, "runs": runs, "errors": errors}

    # -------------------------------------------------------------------- runs
    def list_runs(self, image_key: str | None = None) -> list[dict[str, Any]]:
        return self.store.list_runs(image_key)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.store.get_run(run_id)

    def latest_run_for_image(self, image_key: str) -> dict[str, Any] | None:
        runs = self.store.list_runs(image_key)
        return self.store.get_run(runs[0]["run_id"]) if runs else None

    def get_run_final_predictions(self, run_id: str) -> list[dict[str, Any]]:
        return [
            p
            for p in self.store.get_raw_predictions(run_id, included_only=True)
        ]

    # ------------------------------------------------------------- annotations
    def save_annotations(
        self,
        image_key: str,
        boxes: Iterable[Mapping[str, Any]],
        *,
        confirmed: bool = False,
        note: str = "",
        pending_changes: Sequence[Mapping[str, Any]] = (),
        source_run_id: str | None = None,
    ) -> dict[str, Any]:
        image = self.get_image(image_key)
        normalized = normalize_annotation_boxes(boxes)
        return self.store.save_annotation_revision(
            image_key=image.image_key,
            image_sha256=image.sha256,
            boxes=normalized,
            status="confirmed" if confirmed else "draft",
            note=note,
            source_run_id=source_run_id,
            pending_changes=pending_changes,
        )

    def latest_annotation(self, image_key: str) -> dict[str, Any] | None:
        return self.store.get_latest_annotation(image_key)

    def annotation_revisions(self, image_key: str | None = None) -> list[dict[str, Any]]:
        return self.store.list_annotation_revisions(image_key)

    def annotation_history(self, image_key: str | None = None) -> list[dict[str, Any]]:
        return self.store.list_history(image_key)

    # -------------------------------------------------------------- evaluation
    def evaluate_config(self, config_id: str) -> dict[str, Any]:
        images = self.list_images()
        image_map = {image.image_key: image for image in images}
        all_runs = self.store.list_runs()
        config_runs = [run for run in all_runs if run["config_id"] == config_id]
        if not config_runs:
            raise KeyError(f"配置不存在：{config_id}")
        latest_runs: dict[str, dict[str, Any]] = {}
        for run in config_runs:  # store 已按时间降序
            latest_runs.setdefault(run["image_key"], run)
        first = config_runs[0]
        latest_annotations = self.store.latest_annotations_by_image()

        confirmed_real = 0
        excluded_unconfirmed = 0
        excluded_demo = 0
        missing_runs_for_confirmed = 0
        stale_annotations = 0
        stale_runs = 0
        items: list[dict[str, Any]] = []
        real_latest_runs: list[dict[str, Any]] = []
        for image in images:
            run = latest_runs.get(image.image_key)
            if image.is_demo:
                excluded_demo += 1
                continue
            annotation = latest_annotations.get(image.image_key)
            confirmed = (
                annotation is not None
                and annotation.get("status") == "confirmed"
                and annotation.get("image_sha256") == image.sha256
            )
            if annotation is not None and annotation.get("image_sha256") != image.sha256:
                stale_annotations += 1
            if confirmed:
                confirmed_real += 1
            else:
                excluded_unconfirmed += 1
            if run is None:
                if confirmed:
                    missing_runs_for_confirmed += 1
                continue
            if run["image_sha256"] != image.sha256:
                stale_runs += 1
                continue
            real_latest_runs.append(run)
            if not confirmed:
                continue
            predictions = self.store.get_raw_predictions(run["run_id"], included_only=True)
            prediction_dicts = [
                {
                    "category": p["category"],
                    "label": p["label"],
                    "bounding_box": p["bounding_box"],
                    "confidence": p["confidence"],
                    "id": p["prediction_id"],
                }
                for p in predictions
            ]
            ground_truths = [
                {
                    "category": b["category"],
                    "label": b["label"],
                    "bounding_box": b["bounding_box"],
                    "confidence": b.get("confidence"),
                    "id": b.get("id"),
                }
                for b in annotation["snapshot"]
            ]
            items.append(
                {
                    "image_key": image.image_key,
                    "image_sha256": image.sha256,
                    "annotation_revision": annotation["revision_number"],
                    "run_id": run["run_id"],
                    "predictions": prediction_dicts,
                    "ground_truths": ground_truths,
                    "extra": {
                        "run_id": run["run_id"],
                        "image_sha256": image.sha256,
                        "annotation_revision": annotation["revision_number"],
                        "inference_ms": run["timing"].get("inference_ms"),
                        "peak_allocated_mib": run["memory"].get("peak_allocated_mib"),
                        "peak_reserved_mib": run["memory"].get("peak_reserved_mib"),
                        "used_gpu": bool(run["memory"].get("cuda_active")),
                    },
                }
            )

        vocab_rows = first["vocabulary"]
        categories = [str(row["category"]) for row in vocab_rows]
        category_labels = {str(row["category"]): str(row["label"]) for row in vocab_rows}
        for item in items:
            for box in [*item["predictions"], *item["ground_truths"]]:
                category = str(box["category"])
                category_labels.setdefault(category, str(box.get("label") or category))
                if category not in categories:
                    categories.append(category)
        metrics = evaluate_confirmed_annotations(
            items,
            categories=categories,
            category_labels=category_labels,
            iou_threshold=0.5,
        )
        inference_times = [
            float(run["timing"]["inference_ms"])
            for run in real_latest_runs
            if run["timing"].get("inference_ms") is not None
        ]
        peaks = [
            float(run["memory"]["peak_allocated_mib"])
            for run in real_latest_runs
            if run["memory"].get("peak_allocated_mib") is not None
        ]
        raw_counts: dict[str, dict[str, Any]] = {}
        for category in categories:
            raw_counts[category] = {
                "category": category,
                "label": category_labels.get(category, category),
                "count": 0,
            }
        for run in real_latest_runs:
            for p in self.store.get_raw_predictions(run["run_id"], included_only=True):
                bucket = raw_counts.setdefault(
                    p["category"],
                    {"category": p["category"], "label": p["label"], "count": 0},
                )
                bucket["count"] += 1
        return {
            "config_id": config_id,
            "config_name": first["config_name"],
            "vocabulary_name": first["vocabulary_name"],
            "config": first["config"],
            "vocab_size": len(vocab_rows),
            "box_threshold": first["config"]["box_threshold"],
            "text_threshold": first["config"]["text_threshold"],
            "nms_enabled": first["config"]["nms_enabled"],
            "nms_iou_threshold": first["config"]["nms_iou_threshold"],
            "created_at_latest": max(run["created_at"] for run in config_runs),
            "dataset_images": len(images),
            "real_images": sum(1 for image in images if not image.is_demo),
            "demo_images": sum(1 for image in images if image.is_demo),
            "runs_for_current_images": len(real_latest_runs),
            "confirmed_real_images": confirmed_real,
            "excluded_unconfirmed_images": excluded_unconfirmed,
            "excluded_demo_images": excluded_demo,
            "missing_runs_for_confirmed": missing_runs_for_confirmed,
            "stale_annotations": stale_annotations,
            "stale_runs_excluded": stale_runs,
            "evaluated_images": metrics["evaluated_images"],
            "status": metrics["status"],
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "per_class": metrics["per_class"],
            "per_image": metrics["per_image"],
            "raw_detection_counts": list(raw_counts.values()),
            "mean_inference_ms": round(sum(inference_times) / len(inference_times), 3) if inference_times else None,
            "min_inference_ms": round(min(inference_times), 3) if inference_times else None,
            "max_inference_ms": round(max(inference_times), 3) if inference_times else None,
            "max_peak_allocated_mib": round(max(peaks), 3) if peaks else None,
            "runs_used": [run["run_id"] for run in real_latest_runs],
        }

    def config_comparisons(self) -> list[dict[str, Any]]:
        config_ids: list[str] = []
        latest_seen: dict[str, str] = {}
        for run in self.store.list_runs():
            cid = run["config_id"]
            if cid not in latest_seen:
                latest_seen[cid] = run["created_at"]
                config_ids.append(cid)
        results = [self.evaluate_config(cid) for cid in config_ids]
        results.sort(key=lambda item: item.get("created_at_latest") or "", reverse=True)
        return results

    def list_all_runs(self) -> list[dict[str, Any]]:
        return self.store.list_runs()
