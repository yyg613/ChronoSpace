"""后处理：同类 NMS 与诊断元数据（纯 Python，不依赖 torch）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from chronospace.perception.schema import DetectedObject


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个归一化 xyxy 框的交并比 IoU；退化框返回 0。"""

    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return min(1.0, max(0.0, intersection / union))


@dataclass(frozen=True)
class NmsCandidate:
    """NMS 前候选及保留/抑制诊断；索引按置信度降序后的候选顺序。"""

    detection: DetectedObject
    kept: bool
    included: bool
    suppressed_by: int | None
    iou_with_suppressor: float | None


@dataclass(frozen=True)
class NmsResult:
    candidates: tuple[NmsCandidate, ...]
    detections: tuple[DetectedObject, ...]
    truncated: int


def apply_class_aware_nms(
    detections: Sequence[DetectedObject],
    *,
    iou_threshold: float | None = 0.45,
    max_detections: int | None = None,
) -> NmsResult:
    """仅对同一 ``category`` 做贪心非极大值抑制，并保留被抑制框的审计信息。

    - 输入先按置信度降序排序（同分时按类别/框排序，保证确定性）；
    - 仅当两个框类别相同且 IoU **大于** ``iou_threshold`` 时抑制较低置信度框；
    - ``iou_threshold=None`` 关闭 NMS；否则阈值必须在 (0, 1]；
    - ``max_detections`` 在 NMS 后截断最终输出，候选诊断仍保留；
    - 此函数不修改输入对象，原始候选与输出检测分离。
    """

    if iou_threshold is not None:
        if isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (int, float)):
            raise ValueError("iou_threshold 必须为数值或 None")
        threshold = float(iou_threshold)
        if not (0.0 < threshold <= 1.0):
            raise ValueError("iou_threshold 必须在 (0, 1] 之间；关闭 NMS 请使用 None")
    else:
        threshold = None
    if max_detections is not None:
        if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 1:
            raise ValueError("max_detections 必须为正整数或 None")

    ordered = sorted(
        enumerate(detections),
        key=lambda item: (
            -item[1].confidence,
            item[1].category,
            tuple(item[1].bounding_box),
            item[0],
        ),
    )
    sorted_dets = [item[1] for item in ordered]
    count = len(sorted_dets)
    kept = [True] * count
    suppressed_by: list[int | None] = [None] * count
    iou_with: list[float | None] = [None] * count
    if threshold is not None:
        for i in range(count):
            if not kept[i]:
                continue
            keeper = sorted_dets[i]
            for j in range(i + 1, count):
                if not kept[j] or sorted_dets[j].category != keeper.category:
                    continue
                iou = box_iou(keeper.bounding_box, sorted_dets[j].bounding_box)
                if iou > threshold:
                    kept[j] = False
                    suppressed_by[j] = i
                    iou_with[j] = iou
    kept_indices = [i for i in range(count) if kept[i]]
    included_indices = set(kept_indices if max_detections is None else kept_indices[:max_detections])
    truncated = max(0, len(kept_indices) - len(included_indices))
    candidates = tuple(
        NmsCandidate(
            detection=sorted_dets[i],
            kept=kept[i],
            included=i in included_indices,
            suppressed_by=suppressed_by[i],
            iou_with_suppressor=iou_with[i],
        )
        for i in range(count)
    )
    final = tuple(sorted_dets[i] for i in kept_indices if i in included_indices)
    return NmsResult(candidates=candidates, detections=final, truncated=truncated)
