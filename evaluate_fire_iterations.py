# -*- coding: utf-8 -*-
"""
Evaluate all trained iterations on val/test and write one CSV table.

Example:
python evaluate_fire_iterations.py --data /path/to/data.yaml --project runs_fire_iterations --split test
"""

from pathlib import Path
import argparse
import csv
from datetime import datetime

# Must import/register before checkpoint or custom YAML usage.
from fire_modules import register_ultralytics_modules
register_ultralytics_modules()

from ultralytics import YOLO  # noqa: E402


ROOT = Path(__file__).resolve().parent

# 复用既有汇总器：会更新 G:\大创\111\D-Fire\runs\fire_experiment_results.xlsx。
from evaluate_experiment import _append_csv, count_fire_data  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default=str(ROOT / "data.yaml"))
    p.add_argument("--project", type=str, default=str(ROOT / "runs_fire_iterations"))
    p.add_argument(
        "--splits", type=str, default="train,val,test",
        help="comma-separated splits to evaluate; default: train,val,test",
    )
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    return p.parse_args()


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def extract_map75(box):
    # Ultralytics stores AP over IoU thresholds 0.50:0.05:0.95.
    # Index 5 corresponds to IoU=0.75.
    try:
        all_ap = box.all_ap
        return float(all_ap[:, 5].mean())
    except Exception:
        return float("nan")


def main():
    args = parse_args()
    project = Path(args.project)

    run_dirs = sorted(
        d for d in project.glob("*")
        if d.is_dir() and (d / "weights" / "best.pt").exists()
    )
    if not run_dirs:
        raise FileNotFoundError(f"No trained runs with weights/best.pt found under: {project}")

    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    if not splits or any(x not in {"train", "val", "test"} for x in splits):
        raise ValueError("--splits 只能包含 train、val、test，例如 train,val,test")

    rows = []
    for run_dir in run_dirs:
        best = run_dir / "weights" / "best.pt"
        print(f"\nEvaluating {run_dir.name}: {best}")

        # fire_modules.py has already been imported, so checkpoint classes are resolvable.
        model = YOLO(str(best))
        for split in splits:
            print(f"  Split: {split}")
            image_count, target_count = count_fire_data(split)
            metrics = model.val(
                data=args.data,
                split=split,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                classes=[0],  # 与既有实验一致：仅统计 D-Fire 类别 0（fire）。
                conf=args.conf,
                iou=args.iou,
                plots=True,
                verbose=True,
            )
            box = metrics.box
            rows.append({
                "experiment": run_dir.name,
                "split": split,
                "images": image_count,
                "targets": target_count,
                "precision": f"{safe_float(getattr(box, 'mp', float('nan'))):.6f}",
                "recall": f"{safe_float(getattr(box, 'mr', float('nan'))):.6f}",
                "mAP50": f"{safe_float(getattr(box, 'map50', float('nan'))):.6f}",
                "mAP50_95": f"{safe_float(getattr(box, 'map', float('nan'))):.6f}",
                "mAP75": f"{extract_map75(box):.6f}",
                "preprocess_ms": f"{float(metrics.speed['preprocess']):.3f}",
                "weights": str(best),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })

    out_csv = project / "comparison_fire_all_splits.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nComparison:")
    for r in rows:
        print(
            f"{r['experiment']:<45} "
            f"{r['split']:<5} P={float(r['precision']):.4f} R={float(r['recall']):.4f} "
            f"mAP50={float(r['mAP50']):.4f} mAP50-95={float(r['mAP50_95']):.4f} mAP75={float(r['mAP75']):.4f}"
        )
    print(f"\nSaved: {out_csv}")
    _append_csv(rows)
    print("Excel updated: G:\\大创\\111\\D-Fire\\runs\\fire_experiment_results.xlsx")


if __name__ == "__main__":
    main()
