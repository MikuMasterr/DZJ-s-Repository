"""Export fire-only validation and test metrics for the formal YOLO11n baseline.

Run this only after train.py has finished and written weights/best.pt.
It does not retrain the model or change the baseline training parameters.
"""
import csv
import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(r"G:\dfire")
RUN_NAME = "baseline_yolo11n_fire_640"
DATA = ROOT / "data.yaml"
RUN_DIR = ROOT / "runs" / RUN_NAME
BEST_WEIGHTS = RUN_DIR / "weights" / "best.pt"
EVAL_BATCH = 16


def evaluate_split(model: YOLO, split: str) -> dict:
    metrics = model.val(
        data=str(DATA),
        split=split,
        classes=[0],  # D-Fire class 0 = fire; smoke labels are excluded here.
        imgsz=640,
        batch=EVAL_BATCH,
        device=0,
        project=str(ROOT / "runs"),
        name=f"{RUN_NAME}_{split}_fire_eval",
        exist_ok=True,
    )
    return {
        "split": split,
        "class": "fire",
        "precision": round(float(metrics.box.mp), 6),
        "recall": round(float(metrics.box.mr), 6),
        "mAP50": round(float(metrics.box.map50), 6),
        "mAP50_95": round(float(metrics.box.map), 6),
    }


def main() -> None:
    if not BEST_WEIGHTS.exists():
        raise FileNotFoundError(f"Training is not complete; best weights not found: {BEST_WEIGHTS}")

    model = YOLO(str(BEST_WEIGHTS))
    report = [
        evaluate_split(model, "train"),
        evaluate_split(model, "val"),
        evaluate_split(model, "test"),
    ]
    payload = {
        "model": "YOLO11n",
        "image_size": 640,
        "configured_epochs": 100,
        "completed_epochs": 5,
        "note": "Training was interrupted during epoch 6; this is an interim baseline based on best.pt from epoch 5.",
        "weights": str(BEST_WEIGHTS),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": report,
    }

    with (RUN_DIR / "evaluation_fire_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    with (RUN_DIR / "evaluation_fire_metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)

    print("Evaluation exported to:", RUN_DIR / "evaluation_fire_metrics.csv")


if __name__ == "__main__":
    main()
