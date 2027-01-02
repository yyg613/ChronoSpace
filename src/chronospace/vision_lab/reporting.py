"""实验对比 CSV 导出（只在有数据时输出真实值；空指标写空单元格，不伪造）。"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from typing import Any

COMPARISON_COLUMNS = [
    "config_id",
    "config_name",
    "vocabulary_name",
    "vocab_size",
    "box_threshold",
    "text_threshold",
    "nms_enabled",
    "nms_iou_threshold",
    "runs_for_current_images",
    "confirmed_real_images",
    "evaluated_images",
    "excluded_unconfirmed_images",
    "excluded_demo_images",
    "missing_runs_for_confirmed",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "mean_inference_ms",
    "min_inference_ms",
    "max_inference_ms",
    "max_peak_allocated_mib",
    "status",
]
PER_CLASS_COLUMNS = [
    "config_id",
    "config_name",
    "category",
    "label",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
]


def _fmt(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".") if value else "0"
    return value


def comparison_to_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(COMPARISON_COLUMNS)
    for row in rows:
        writer.writerow([_fmt(row.get(column)) for column in COMPARISON_COLUMNS])
    return buffer.getvalue()


def per_class_to_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(PER_CLASS_COLUMNS)
    for config in rows:
        if config.get("status") != "evaluated" or not config.get("evaluated_images"):
            continue
        for item in config.get("per_class", []):
            writer.writerow(
                [
                    _fmt(config.get("config_id")),
                    _fmt(config.get("config_name")),
                    _fmt(item.get("category")),
                    _fmt(item.get("label")),
                    _fmt(item.get("tp")),
                    _fmt(item.get("fp")),
                    _fmt(item.get("fn")),
                    _fmt(item.get("precision")),
                    _fmt(item.get("recall")),
                    _fmt(item.get("f1")),
                ]
            )
    return buffer.getvalue()


RAW_RUN_COLUMNS = [
    "run_id",
    "batch_id",
    "created_at",
    "image_key",
    "is_demo",
    "config_id",
    "config_name",
    "raw_prediction_count",
    "mapped_candidate_count",
    "nms_suppressed_count",
    "final_detection_count",
    "inference_ms",
    "peak_allocated_mib",
    "peak_reserved_mib",
]


def raw_runs_to_csv(runs: Sequence[Mapping[str, Any]]) -> str:
    """只读的原始运行记录 CSV（不是准确率指标）。"""

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(RAW_RUN_COLUMNS)
    for run in runs:
        diag = run.get("diagnostics", {})
        timing = run.get("timing", {})
        memory = run.get("memory", {})
        writer.writerow(
            [
                _fmt(run.get("run_id")),
                _fmt(run.get("batch_id")),
                _fmt(run.get("created_at")),
                _fmt(run.get("image_key")),
                _fmt(bool(run.get("is_demo"))),
                _fmt(run.get("config_id")),
                _fmt(run.get("config_name")),
                _fmt(diag.get("raw_prediction_count")),
                _fmt(diag.get("mapped_candidate_count")),
                _fmt(diag.get("nms_suppressed_count")),
                _fmt(diag.get("final_detection_count")),
                _fmt(timing.get("inference_ms")),
                _fmt(memory.get("peak_allocated_mib")),
                _fmt(memory.get("peak_reserved_mib")),
            ]
        )
    return buffer.getvalue()
