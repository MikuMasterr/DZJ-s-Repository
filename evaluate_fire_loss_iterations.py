# -*- coding: utf-8 -*-
"""Uniformly evaluate E0-E5 best.pt checkpoints and export CSV."""

from pathlib import Path
import argparse
import csv
from datetime import datetime
import sys

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from custom_modules import register_custom_modules  # noqa: E402
register_custom_modules()
from evaluate_experiment import _append_csv, count_fire_data  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=str, default=str(PROJECT_ROOT / "runs_fire_loss_iterations"))
    p.add_argument("--data", type=str, default=str(PROJECT_ROOT / "data.yaml"))
    p.add_argument("--splits", type=str, default="train,val,test")
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    return p.parse_args()


def infer_imgsz(run_name: str) -> int:
    token = run_name.rsplit("_img", 1)
    if len(token) == 2:
        try:
            return int(token[1])
        except ValueError:
            pass
    return 640


def map75(box):
    try:
        return float(box.all_ap[:, 5].mean())
    except Exception:
        return float("nan")


def main():
    args = parse_args()
    project = Path(args.project)
    runs = sorted([p for p in project.iterdir() if p.is_dir() and (p / "weights" / "best.pt").exists()])
    if not runs:
        raise FileNotFoundError(f"No run folders with weights/best.pt under {project}")

    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    if not splits or any(x not in {"train", "val", "test"} for x in splits):
        raise ValueError("--splits 只能包含 train、val、test，例如 train,val,test")

    rows = []
    for run in runs:
        imgsz = infer_imgsz(run.name)
        best = run / "weights" / "best.pt"
        print(f"Evaluating {run.name}, imgsz={imgsz}")
        model = YOLO(str(best))
        for split in splits:
            image_count, target_count = count_fire_data(split)
            metrics = model.val(
                data=args.data,
                split=split,
                imgsz=imgsz,
                batch=args.batch,
                device=args.device,
                classes=[0],  # 与全部既有表格保持一致：仅统计 fire。
                conf=args.conf,
                iou=args.iou,
                plots=True,
                verbose=False,
            )
            box = metrics.box
            rows.append({
                "experiment": run.name,
                "split": split,
                "images": image_count,
                "targets": target_count,
                "precision": f"{float(box.mp):.6f}",
                "recall": f"{float(box.mr):.6f}",
                "mAP50": f"{float(box.map50):.6f}",
                "mAP50_95": f"{float(box.map):.6f}",
                "mAP75": f"{map75(box):.6f}",
                "preprocess_ms": f"{float(metrics.speed['preprocess']):.3f}",
                "weights": str(best),
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })

    out = project / "comparison_fire_all_splits.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n" + "-" * 105)
    for r in rows:
        print(
            f"{r['experiment']:<35} {r['split']:<5} "
            f"P={float(r['precision']):.4f} R={float(r['recall']):.4f} "
            f"mAP50={float(r['mAP50']):.4f} mAP75={float(r['mAP75']):.4f} mAP50-95={float(r['mAP50_95']):.4f}"
        )
    print(f"\nSaved: {out}")
    _append_csv(rows)
    print(f"Excel updated: {PROJECT_ROOT / 'runs' / 'fire_experiment_results.xlsx'}")


if __name__ == "__main__":
    main()
