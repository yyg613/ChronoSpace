"""批量运行视觉实验对比配置（原始词表 / 扩展词表）并导出真实记录。

示例（在项目根目录、视觉环境中运行）：
    .\.venv-vision\Scripts\python.exe scripts\run_vision_lab_experiments.py --configs original extended

- 复用本地 Grounding DINO Tiny，模型只加载一次；
- 每张图片的原始预测、阈值、NMS 元数据与耗时/显存写入独立实验库；
- 只导出 CSV/JSON 记录，不导出原图、不上传任何内容、不写主应用数据库。
- 不会创建人工确认标注，因此没有人工确认时指标为空（不伪造准确率）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chronospace.vision_lab.reporting import (  # noqa: E402
    comparison_to_csv,
    per_class_to_csv,
    raw_runs_to_csv,
)
from chronospace.vision_lab.service import LabService  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="运行视觉实验对比配置并导出真实记录")
    parser.add_argument("--configs", nargs="+", default=["original", "extended"], choices=["original", "extended"])
    parser.add_argument("--dataset-dir", default=None, help="默认 experiments/datasets/desktop")
    parser.add_argument("--lab-data-dir", default=None, help="默认 experiments/vision_lab")
    parser.add_argument("--model-dir", default=None, help="默认 models/grounding-dino-tiny")
    parser.add_argument("--device", default="auto", help="auto / cuda / cpu")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--no-nms", action="store_true")
    parser.add_argument("--image", action="append", default=None, help="只运行指定 image_key（可重复）")
    parser.add_argument("--export-dir", default=None, help="默认 <lab-data-dir>/exports")
    args = parser.parse_args()

    service = LabService(
        dataset_dir=args.dataset_dir,
        data_dir=args.lab_data_dir,
        model_dir=args.model_dir,
        device=args.device,
    )
    images = service.list_images()
    if not images:
        print("数据集中没有图片。", file=sys.stderr)
        return 1
    keys = args.image or [image.image_key for image in images]
    export_dir = Path(args.export_dir) if args.export_dir else service.data_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("ChronoSpace 视觉实验：原始词表 vs 扩展词表 真实运行记录")
    print("=" * 78)
    print(f"数据集：{service.dataset_dir}（{len(images)} 张，其中真实 {sum(not i.is_demo for i in images)}、演示 {sum(i.is_demo for i in images)}）")
    print(f"实验库：{service.store.db_path}")
    print(f"模型：{service.model_info().get('repo_id')} @ {service.model_info().get('revision')}")
    print(f"参数：box={args.box_threshold} text={args.text_threshold} NMS={'关闭' if args.no_nms else args.nms_iou}")
    print(f"设备：{args.device}（GPU 优先 / CPU 备用；权重只在首次推理前加载一次）")

    all_new_runs: list[dict] = []
    for vocab_id in args.configs:
        print("\n" + "-" * 78)
        print(f"配置：{vocab_id} · 开始批量推理（模型加载累计 {service.model_load_count} 次）")
        batch = service.run_batch(
            keys,
            vocab_id,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_enabled=not args.no_nms,
            nms_iou_threshold=args.nms_iou,
            max_detections=50,
        )
        all_new_runs.extend(batch["runs"])
        if batch["errors"]:
            print("错误：")
            for error in batch["errors"]:
                print("  -", error["image_key"], error["error"])
        for run in batch["runs"]:
            final = [p for p in run["raw_predictions"] if p["included_in_final"]]
            suppressed = [p for p in run["raw_predictions"] if not p["nms_kept"]]
            memory = run["memory"].get("peak_allocated_mib")
            print(f"\n  {Path(run['image_key']).name} | {len(final)} 个最终检出 | 推理 {run['timing']['inference_ms']:.1f} ms | 峰值显存 {('—' if memory is None else f'{memory:.1f} MiB')}")
            print(f"    run_id={run['run_id']} config_id={run['config_id']} | 原始候选 {len(run['raw_predictions'])} · NMS 抑制 {len(suppressed)}")
            if final:
                for p in final:
                    print(f"    - {p['label']}({p['category']}) {p['confidence']:.4f} raw={p['raw_label']!r} box={[round(v, 4) for v in p['bounding_box']]}")
            else:
                print("    （该配置在阈值下没有最终检测）")
        # 每次配置后重新计算对比，便于看最新结果
    print("\n" + "=" * 78)
    print(f"模型在整个进程中的加载次数：{service.model_load_count}（应为 1）")
    print(f"本次新增运行记录：{len(all_new_runs)} 条；实验库累计：{len(service.list_all_runs())} 条")

    comparisons = service.config_comparisons()
    raw_runs = service.list_all_runs()
    (export_dir / "config_comparison.csv").write_text("\ufeff" + comparison_to_csv(comparisons), encoding="utf-8")
    (export_dir / "per_class_metrics.csv").write_text("\ufeff" + per_class_to_csv(comparisons), encoding="utf-8")
    (export_dir / "raw_runs.csv").write_text("\ufeff" + raw_runs_to_csv(raw_runs), encoding="utf-8")
    detail = []
    for run in raw_runs:
        full = service.get_run(run["run_id"])
        if full is not None:
            detail.append(full)
    (export_dir / "raw_predictions.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已导出（仅本机、experiments/vision_lab 已忽略，不提交 Git）：")
    for name in ("config_comparison.csv", "per_class_metrics.csv", "raw_runs.csv", "raw_predictions.json"):
        print("  ", export_dir / name)
    print("\n配置对比（指标列只有人工确认的真实标注才非空）：")
    for c in comparisons:
        print(
            f"  {c['config_name']} | 配置 {c['config_id']} | 已运行 {c['runs_for_current_images']} 张 | "
            f"已确认真实标注 {c['confirmed_real_images']} 张 | 参与评测 {c['evaluated_images']} 张 | "
            f"Precision={c['precision']} Recall={c['recall']} F1={c['f1']} | 状态 {c['status']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
