"""Grounding DINO Tiny 本地零样本检测器。

设计约束：
- 只从本地目录加载权重（``local_files_only=True``），导入与加载阶段均设置离线环境变量；
- 默认优先使用 CUDA，显式 ``cpu`` 或没有可用 GPU 时使用 CPU 备用模式；
- 输出同时提供严格 ``DetectedObject`` 列表与原始诊断信息（未映射标签、无效框数量）；
- 不下载模型、不上传图片、不调用付费 API、不训练参数。
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any

# 必须在导入 transformers / huggingface_hub 之前设置，保证运行阶段不访问模型中心。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
)

from chronospace.perception.base import ObjectDetector, SceneImage  # noqa: E402
from chronospace.perception.schema import DetectedObject  # noqa: E402
from chronospace.vision.postprocess import apply_class_aware_nms  # noqa: E402
from chronospace.vision.runtime import missing_model_files, resolve_model_dir  # noqa: E402
from chronospace.vision.taxonomy import (  # noqa: E402
    DEFAULT_TEXT_PROMPT,
    TARGET_CLASSES,
    TargetClass,
    build_text_prompt,
    convert_predictions,
)

DEFAULT_NMS_IOU: float = 0.45
_UNSET = object()


@dataclass(frozen=True)
class DetectionOutcome:
    """一次图片检测的完整结果与诊断信息。"""

    detections: tuple[DetectedObject, ...]
    raw_prediction_count: int
    unmapped_labels: tuple[str, ...]
    skipped_unmapped: int
    skipped_invalid: int
    truncated: int
    text_prompt: str
    box_threshold: float
    text_threshold: float
    image_width: int
    image_height: int
    # Task 003：NMS 前的全部映射候选及每个候选的保留/抑制诊断。
    raw_candidates: tuple[DetectedObject, ...] = ()
    nms_kept: tuple[bool, ...] = ()
    nms_included: tuple[bool, ...] = ()
    nms_suppressed_by: tuple[int | None, ...] = ()
    nms_iou: tuple[float | None, ...] = ()
    nms_iou_threshold: float | None = None
    nms_suppressed_count: int = 0


def _validate_threshold(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为数值")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"{name} 必须在 0 到 1 之间")
    return numeric


def _validate_nms_iou(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("nms_iou_threshold 必须为数值或 None")
    numeric = float(value)
    if not math.isfinite(numeric) or not (0.0 < numeric <= 1.0):
        raise ValueError("nms_iou_threshold 必须在 (0, 1] 之间；关闭 NMS 请使用 None")
    return numeric


def resolve_device(requested: str) -> str:
    """根据请求选择运行设备，不加载模型。

    ``auto``：有可用 CUDA 时返回 ``cuda``，否则返回 ``cpu``；
    ``cpu``：强制 CPU；``cuda`` / ``cuda:N``：强制 GPU，CUDA 不可用时抛错。
    """

    if not isinstance(requested, str):
        raise ValueError("device 必须为 auto、cpu、cuda 或 cuda:N")
    normalized = requested.strip().lower()
    if normalized == "cpu":
        return "cpu"
    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized == "cuda" or normalized.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "请求使用 CUDA，但当前 PyTorch 检测不到可用 GPU。"
                "请检查 NVIDIA 驱动与 GPU 版 PyTorch；或改用 --device cpu 显式使用 CPU 备用模式。"
            )
        if normalized.startswith("cuda:"):
            try:
                index = int(normalized.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError("CUDA 设备编号无效，应形如 cuda:0") from exc
            if index < 0 or index >= torch.cuda.device_count():
                raise ValueError(
                    f"CUDA 设备编号 {index} 不存在；当前可见 GPU 数量为 {torch.cuda.device_count()}。"
                )
        return normalized
    raise ValueError("device 仅支持 auto、cpu、cuda 或 cuda:N")


class GroundingDinoDetector(ObjectDetector):
    """使用本地 Grounding DINO Tiny 权重的开放词汇检测器。

    继承现有 ``ObjectDetector`` 抽象以保持可替换性；除标准 ``detect`` 外还提供
    带诊断信息的 ``detect_image`` 供测试脚本使用。运行时设置离线环境变量，模型
    只从 ``model_dir`` 读取；实例创建后不发起任何网络请求，也不上传图片。
    """

    algorithm_name = "grounding-dino-tiny-local-v1"

    def __init__(
        self,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        device: str = "auto",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        max_detections: int = 50,
        text_prompt: str = DEFAULT_TEXT_PROMPT,
        target_classes: tuple[TargetClass, ...] = TARGET_CLASSES,
        nms_iou_threshold: float | None = DEFAULT_NMS_IOU,
    ) -> None:
        self.model_dir = resolve_model_dir(model_dir)
        self.requested_device = device
        self.box_threshold = _validate_threshold("box_threshold", box_threshold)
        self.text_threshold = _validate_threshold("text_threshold", text_threshold)
        if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 1:
            raise ValueError("max_detections 必须为正整数")
        if not isinstance(text_prompt, str) or not text_prompt.strip():
            raise ValueError("text_prompt 不能为空")
        target_tuple = tuple(target_classes)
        if not target_tuple:
            raise ValueError("target_classes 不能为空")
        if len({target.category for target in target_tuple}) != len(target_tuple):
            raise ValueError("target_classes 的类别代码不能重复")
        if any(
            not target.category.strip() or not target.label.strip() or not target.prompt.strip()
            for target in target_tuple
        ):
            raise ValueError("每个目标类别都必须有非空的 category、label 与 prompt")
        self.max_detections = max_detections
        self.text_prompt = text_prompt.strip()
        self.target_classes = target_tuple
        self.nms_iou_threshold = _validate_nms_iou(nms_iou_threshold)
        self.fallback_reason: str | None = None
        self._class_token_positions: dict[str, tuple[int, ...]] = {}
        self._prompt_token_ids: list[int] | None = None
        self._load()

    def _load(self) -> None:
        """从本地目录加载处理器与权重，并按设备参数优先选择 CUDA。"""

        missing = missing_model_files(self.model_dir)
        if missing:
            raise FileNotFoundError(
                f"本地模型目录不完整：{self.model_dir}；缺少 {', '.join(missing)}。"
                "请先在项目根目录运行 setup_vision.ps1（或 "
                "scripts/download_vision_model.py）；运行推理时不会联网下载。"
            )
        selected = resolve_device(self.requested_device)
        if (
            selected == "cpu"
            and self.requested_device.strip().lower() == "auto"
        ):
            self.fallback_reason = "CUDA 不可用，已自动使用 CPU 备用模式。"
        # 输入只来自本地目录；填充/缩放/分词由本地 preprocessor_config 与 tokenizer 决定。
        self.processor: Any = AutoProcessor.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        model: Any = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        if selected.startswith("cuda"):
            try:
                model = model.to(selected)
            except Exception as exc:
                if self.requested_device.strip().lower() != "auto":
                    raise RuntimeError(
                        f"无法把模型移动到 {selected}：{type(exc).__name__}: {exc}。"
                        "可改用 --device cpu 使用 CPU 备用模式。"
                    ) from exc
                # auto 模式且 GPU 初始化失败：清理显存后回退 CPU，保证仍可完成识别。
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                self.fallback_reason = (
                    f"CUDA 初始化失败（{type(exc).__name__}），已自动回退 CPU 备用模式。"
                )
                selected = "cpu"
                model = model.to("cpu")
        model.eval()
        self.model = model
        self.device = selected
        self._prepare_class_token_positions()

    def _prepare_class_token_positions(self) -> None:
        """预先计算每个目标提示短语在文本提示词中的 token 位置。

        多类别一起提示时，Grounding DINO 的原始 ``text_labels`` 可能把相邻的
        多个类别合并成一个短语（例如 ``"cell phone wallet"``）。因此不能只按
        原始字符串选类别；检测时改为比较各目标提示词对应 token 概率的最大值。
        """

        tokenizer = self.processor.tokenizer
        self._class_token_positions = {}
        self._prompt_token_ids = None
        if not getattr(tokenizer, "is_fast", False):
            return
        try:
            encoded = tokenizer(
                self.text_prompt,
                add_special_tokens=True,
                return_offsets_mapping=True,
            )
            offsets = encoded["offset_mapping"]
            token_ids = list(encoded["input_ids"])
        except (TypeError, ValueError, NotImplementedError):
            return
        if len(offsets) != len(token_ids):
            return
        prompt_lower = self.text_prompt.casefold()
        positions: dict[str, tuple[int, ...]] = {}
        for target in self.target_classes:
            phrase = target.prompt.casefold()
            char_spans = [
                match.span()
                for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", prompt_lower)
            ]
            if not char_spans:
                continue
            token_indices: list[int] = []
            for token_index, (start, end) in enumerate(offsets):
                if start == end:
                    continue
                if any(start < char_end and end > char_start for char_start, char_end in char_spans):
                    token_indices.append(token_index)
            if token_indices:
                positions[target.category] = tuple(token_indices)
        if positions:
            self._class_token_positions = positions
            self._prompt_token_ids = token_ids

    def set_vocabulary(
        self,
        target_classes: tuple[TargetClass, ...] | list[TargetClass],
        text_prompt: str | None = None,
    ) -> None:
        """切换识别词表而无需重新加载模型权重；提示词由目标顺序自动构建。"""

        targets = tuple(target_classes)
        if not targets:
            raise ValueError("target_classes 不能为空")
        if len({target.category for target in targets}) != len(targets):
            raise ValueError("target_classes 的类别代码不能重复")
        if any(
            not target.category.strip() or not target.label.strip() or not target.prompt.strip()
            for target in targets
        ):
            raise ValueError("每个目标类别都必须有非空的 category、label 与 prompt")
        prompt = build_text_prompt(targets) if text_prompt is None else text_prompt.strip()
        if not prompt:
            raise ValueError("text_prompt 不能为空")
        self.target_classes = targets
        self.text_prompt = prompt
        self._prepare_class_token_positions()

    def _assign_targets_from_token_logits(
        self,
        logits: Any,
        input_ids: Any,
        box_threshold: float,
        text_threshold: float,
    ) -> list[TargetClass | None] | None:
        """按每个目标提示词的 token 最大概率为通过框阈值的 query 选择类别。

        返回列表与后处理保留的 query 顺序一致；结构不匹配或无法对齐时返回 ``None``，
        调用方会回退到原始短语别名映射。
        """

        if not self._class_token_positions or self._prompt_token_ids is None:
            return None
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            return None
        if input_ids[0].detach().cpu().tolist() != self._prompt_token_ids:
            return None
        if logits.ndim != 3 or logits.shape[0] != 1:
            return None
        text_len = input_ids.shape[1]
        if any(max(pos) >= text_len for pos in self._class_token_positions.values()):
            return None
        if any(max(pos) >= logits.shape[-1] for pos in self._class_token_positions.values()):
            return None
        probabilities = torch.sigmoid(logits[0])
        overall_scores = probabilities.max(dim=-1).values
        kept_probabilities = probabilities[overall_scores > box_threshold]
        if kept_probabilities.shape[0] == 0:
            return []
        by_id = {target.category: target for target in self.target_classes}
        ordered_categories = [
            category for category in self._class_token_positions if category in by_id
        ]
        if not ordered_categories:
            return None
        token_positions = [
            torch.tensor(self._class_token_positions[category], dtype=torch.long, device=probabilities.device)
            for category in ordered_categories
        ]
        class_scores = torch.stack(
            [kept_probabilities.index_select(1, pos).max(dim=1).values for pos in token_positions],
            dim=1,
        )
        best_scores, best_indices = class_scores.max(dim=1)
        hints: list[TargetClass | None] = []
        for score_value, index_value in zip(
            best_scores.detach().cpu().tolist(), best_indices.detach().cpu().tolist()
        ):
            if score_value > text_threshold:
                hints.append(by_id[ordered_categories[int(index_value)]])
            else:
                hints.append(None)
        return hints

    @property
    def dtype_name(self) -> str:
        """当前模型参数数据类型名称（V0.1 使用 float32）。"""

        try:
            return str(next(self.model.parameters()).dtype).replace("torch.", "")
        except StopIteration:  # pragma: no cover
            return "unknown"

    def detect_image(
        self,
        image: Image.Image,
        *,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
        nms_iou_threshold: float | None | object = _UNSET,
    ) -> DetectionOutcome:
        """对单张 PIL 图片执行本地推理并返回兼容观测对象与诊断信息。

        计时由调用方围绕本方法进行；本方法包含图像预处理、CPU↔GPU 拷贝、模型前向
        与阈值后处理。阈值和 NMS 可在调用时传入（不修改实例默认值，也无需重载模型）。
        """

        if not isinstance(image, Image.Image):
            raise TypeError("image 必须为 PIL.Image.Image")
        box_t = self.box_threshold if box_threshold is None else _validate_threshold("box_threshold", box_threshold)
        text_t = self.text_threshold if text_threshold is None else _validate_threshold("text_threshold", text_threshold)
        if nms_iou_threshold is _UNSET:
            nms_t = self.nms_iou_threshold
        elif nms_iou_threshold is None:
            nms_t = None
        else:
            nms_t = _validate_nms_iou(nms_iou_threshold)  # type: ignore[arg-type]
        prepared = ImageOps.exif_transpose(image).convert("RGB")
        width, height = prepared.size
        if width <= 0 or height <= 0:
            raise ValueError("图片宽高必须大于 0")
        # 处理器返回 BatchFeature；仅把张量输入移动到模型设备。
        inputs = self.processor(
            images=prepared, text=self.text_prompt, return_tensors="pt"
        )
        moved_inputs = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            outputs = self.model(**moved_inputs)
            post_args = {
                "outputs": outputs,
                "input_ids": moved_inputs["input_ids"],
                "threshold": box_t,
                "text_threshold": text_t,
                "target_sizes": [(height, width)],
            }
            results = self.processor.post_process_grounded_object_detection(**post_args)
            target_hints = self._assign_targets_from_token_logits(
                outputs.logits,
                moved_inputs["input_ids"],
                box_t,
                text_t,
            )

        result = results[0]
        scores = result["scores"].detach().cpu().tolist()
        boxes = result["boxes"].detach().cpu().tolist()
        raw_labels = result.get("text_labels")
        if raw_labels is None:
            raw_labels = result.get("labels", [])
        if isinstance(raw_labels, torch.Tensor):
            raw_labels = raw_labels.detach().cpu().tolist()
        elif not isinstance(raw_labels, (list, tuple)):
            raw_labels = list(raw_labels)
        if len(raw_labels) != len(scores) or len(boxes) != len(scores):
            raise RuntimeError("模型后处理输出长度不一致，无法可靠映射检测结果。")

        label_strings: list[str] = []
        for raw_label in raw_labels:
            if isinstance(raw_label, str):
                label_strings.append(raw_label)
            elif isinstance(raw_label, (list, tuple)):
                label_strings.append(
                    str(self.processor.tokenizer.decode(raw_label, skip_special_tokens=True))
                )
            elif isinstance(raw_label, int):
                label_strings.append(
                    str(self.processor.tokenizer.decode([raw_label], skip_special_tokens=True))
                )
            else:
                label_strings.append(str(raw_label))

        # post_process 的 target_sizes 为原图像素尺寸，返回 xyxy 像素框；
        # 转换为 ChronoSpace 统一的 [0,1] 归一化检测框后再进入类别映射。
        predictions: list[tuple[str, float, list[float]]] = []
        for index in range(len(scores)):
            pixel_box = boxes[index]
            normalized_box = [
                float(pixel_box[0]) / width,
                float(pixel_box[1]) / height,
                float(pixel_box[2]) / width,
                float(pixel_box[3]) / height,
            ]
            predictions.append((label_strings[index], float(scores[index]), normalized_box))
        converted = convert_predictions(
            predictions,
            max_detections=None,
            target_classes=self.target_classes,
            target_hints=target_hints if target_hints is not None and len(target_hints) == len(predictions) else None,
        )
        nms_result = apply_class_aware_nms(
            converted.detections,
            iou_threshold=nms_t,
            max_detections=self.max_detections,
        )
        return DetectionOutcome(
            detections=nms_result.detections,
            raw_prediction_count=len(predictions),
            unmapped_labels=converted.unmapped_labels,
            skipped_unmapped=converted.skipped_unmapped,
            skipped_invalid=converted.skipped_invalid,
            truncated=nms_result.truncated,
            text_prompt=self.text_prompt,
            box_threshold=box_t,
            text_threshold=text_t,
            image_width=width,
            image_height=height,
            raw_candidates=tuple(candidate.detection for candidate in nms_result.candidates),
            nms_kept=tuple(candidate.kept for candidate in nms_result.candidates),
            nms_included=tuple(candidate.included for candidate in nms_result.candidates),
            nms_suppressed_by=tuple(candidate.suppressed_by for candidate in nms_result.candidates),
            nms_iou=tuple(candidate.iou_with_suppressor for candidate in nms_result.candidates),
            nms_iou_threshold=nms_t,
            nms_suppressed_count=sum(1 for candidate in nms_result.candidates if not candidate.kept),
        )

    def detect(self, scene: SceneImage) -> list[DetectedObject]:
        """实现现有 ``ObjectDetector`` 接口：接收 RGB 场景数组，返回检测对象列表。"""

        if not isinstance(scene, SceneImage):
            raise TypeError("scene 必须为 SceneImage")
        image = Image.fromarray(scene.rgb)
        return list(self.detect_image(image).detections)
