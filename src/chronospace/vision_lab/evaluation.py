"""人工确认标注上的目标检测评价：同类别、IoU≥0.5、一对一匹配（纯逻辑）。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from chronospace.vision.postprocess import box_iou

DEFAULT_IOU_THRESHOLD = 0.5


@dataclass(frozen=True)
class BoxMatch:
    prediction_index: int
    ground_truth_index: int
    iou: float
    category: str


@dataclass(frozen=True)
class ImageEvaluation:
    matched: tuple[BoxMatch, ...]
    unmatched_predictions: tuple[int, ...]
    unmatched_ground_truth: tuple[int, ...]
    tp: int
    fp: int
    fn: int


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall <= 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def match_boxes_one_to_one(
    predictions: Sequence[Mapping[str, Any]],
    ground_truths: Sequence[Mapping[str, Any]],
    *,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> ImageEvaluation:
    """同类别、IoU≥阈值的贪心一对一匹配（全局按 IoU 降序，确定性）。

    - 不同类别即使框完全重合也不匹配（计为预测 FP 与真值 FN）；
    - 每个预测、每个真值最多参与一次匹配；
    - 本函数不读取或要求 confidence，只用框与类别。
    """

    if isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (int, float)):
        raise ValueError("iou_threshold 必须为数值")
    threshold = float(iou_threshold)
    if not (0.0 < threshold <= 1.0):
        raise ValueError("iou_threshold 必须在 (0, 1] 之间")
    pairs: list[tuple[float, int, int]] = []
    for pred_index, pred in enumerate(predictions):
        for gt_index, gt in enumerate(ground_truths):
            if str(pred.get("category")) != str(gt.get("category")):
                continue
            iou = box_iou(pred["bounding_box"], gt["bounding_box"])
            if iou >= threshold:
                pairs.append((iou, pred_index, gt_index))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_predictions: set[int] = set()
    used_ground_truths: set[int] = set()
    matched: list[BoxMatch] = []
    for iou, pred_index, gt_index in pairs:
        if pred_index in used_predictions or gt_index in used_ground_truths:
            continue
        used_predictions.add(pred_index)
        used_ground_truths.add(gt_index)
        matched.append(
            BoxMatch(
                prediction_index=pred_index,
                ground_truth_index=gt_index,
                iou=iou,
                category=str(predictions[pred_index]["category"]),
            )
        )
    matched.sort(key=lambda item: item.prediction_index)
    unmatched_predictions = tuple(i for i in range(len(predictions)) if i not in used_predictions)
    unmatched_ground_truths = tuple(i for i in range(len(ground_truths)) if i not in used_ground_truths)
    return ImageEvaluation(
        matched=tuple(matched),
        unmatched_predictions=unmatched_predictions,
        unmatched_ground_truth=unmatched_ground_truths,
        tp=len(matched),
        fp=len(unmatched_predictions),
        fn=len(unmatched_ground_truths),
    )


def _class_bucket(category: str, label: str | None = None) -> dict[str, Any]:
    return {
        "category": category,
        "label": label or category,
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }


def _finalize_metrics(bucket: dict[str, Any]) -> dict[str, Any]:
    tp = int(bucket["tp"])
    fp = int(bucket["fp"])
    fn = int(bucket["fn"])
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _f1(precision, recall)
    return {
        **bucket,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_confirmed_annotations(
    items: Sequence[Mapping[str, Any]],
    *,
    categories: Sequence[str] = (),
    category_labels: Mapping[str, str] | None = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, Any]:
    """在给定（已人工确认、真实）图片条目上计算 P/R/F1 与逐类误检/漏检。

    每个 item: ``{"image_key", "predictions": [...], "ground_truths": [...], "extra": ...}``。
    ``predictions`` 为模型最终保留检测（NMS 后）；``ground_truths`` 为人工确认标注。
    如果 ``items`` 为空，不生成任何准确率指标（字段为 None）。
    """

    labels = dict(category_labels or {})
    order: list[str] = []
    for category in categories:
        if category not in order:
            order.append(category)
    for item in items:
        for key in ("predictions", "ground_truths"):
            for box in item.get(key, []):
                category = str(box.get("category", ""))
                if category and category not in order:
                    order.append(category)
    buckets: dict[str, dict[str, Any]] = {
        category: _class_bucket(category, labels.get(category)) for category in order
    }
    per_image: list[dict[str, Any]] = []
    total_tp = total_fp = total_fn = 0
    for item in items:
        image_key = str(item.get("image_key", ""))
        predictions = list(item.get("predictions", []))
        ground_truths = list(item.get("ground_truths", []))
        result = match_boxes_one_to_one(predictions, ground_truths, iou_threshold=iou_threshold)
        for match in result.matched:
            category = match.category
            buckets.setdefault(category, _class_bucket(category, labels.get(category) or category))
            buckets[category]["tp"] += 1
        for pred_index in result.unmatched_predictions:
            category = str(predictions[pred_index].get("category", ""))
            buckets.setdefault(category, _class_bucket(category, labels.get(category) or category))
            buckets[category]["fp"] += 1
        for gt_index in result.unmatched_ground_truth:
            category = str(ground_truths[gt_index].get("category", ""))
            buckets.setdefault(category, _class_bucket(category, labels.get(category) or category))
            buckets[category]["fn"] += 1
        precision = _ratio(result.tp, result.tp + result.fp)
        recall = _ratio(result.tp, result.tp + result.fn)
        total_tp += result.tp
        total_fp += result.fp
        total_fn += result.fn
        image_result: dict[str, Any] = {
            "image_key": image_key,
            "tp": result.tp,
            "fp": result.fp,
            "fn": result.fn,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
            "predictions_count": len(predictions),
            "ground_truths_count": len(ground_truths),
            "matches": [
                {
                    "prediction_index": m.prediction_index,
                    "ground_truth_index": m.ground_truth_index,
                    "iou": m.iou,
                    "category": m.category,
                }
                for m in result.matched
            ],
        }
        image_result.update(dict(item.get("extra", {})))
        per_image.append(image_result)
    evaluated_images = len(items)
    precision = _ratio(total_tp, total_tp + total_fp) if evaluated_images else None
    recall = _ratio(total_tp, total_tp + total_fn) if evaluated_images else None
    f1 = _f1(precision, recall) if evaluated_images else None
    per_class = (
        [_finalize_metrics(buckets[category]) for category in order if category in buckets]
        if evaluated_images
        else []
    )
    return {
        "status": "evaluated" if evaluated_images else "no_confirmed_annotations",
        "evaluated_images": evaluated_images,
        "tp": total_tp if evaluated_images else None,
        "fp": total_fp if evaluated_images else None,
        "fn": total_fn if evaluated_images else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_class": per_class,
        "per_image": per_image,
        "iou_threshold": float(iou_threshold),
    }
