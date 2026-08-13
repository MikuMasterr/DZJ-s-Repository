# -*- coding: utf-8 -*-
"""
Train the P2 control and three progressive YOLO11n fire-detection iterations.

Recommended scientific use:
- Keep data split, seed, epochs, batch, augmentation and image size identical.
- Each architecture starts from the SAME yolo11n.pt weights by default.
- Compare val/test mAP50-95 first; do not choose a model only by train mAP.

Example:
python train_fire_iterations.py --data /path/to/data.yaml --epochs 150 --batch 16 --device 0

Run only one:
python train_fire_iterations.py --data /path/to/data.yaml --only 02
"""

from pathlib import Path
import argparse
import json
import csv

from fire_modules import register_ultralytics_modules

register_ultralytics_modules()

from ultralytics import YOLO  # noqa: E402


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

MODELS = {
    "00": MODEL_DIR / "00_yolo11n_fire_p2.yaml",
    "01": MODEL_DIR / "01_yolo11n_fire_p2_coordatt.yaml",
    "02": MODEL_DIR / "02_yolo11n_fire_p2_coordatt_dysample.yaml",
    "03": MODEL_DIR / "03_yolo11n_fire_p2_coordatt_dysample_simam.yaml",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default=str(ROOT / "data.yaml"), help="dataset data.yaml")
    p.add_argument("--weights", type=str, default="yolo11n.pt", help="same pretrained start for every ablation")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--project", type=str, default=str(ROOT / "runs_fire_iterations"))
    p.add_argument(
        "--only",
        type=str,
        default="00,01,02,03",
        help="comma-separated model ids, e.g. 00,01,02,03 or 02",
    )
    p.add_argument("--cache", action="store_true")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument(
        "--resume-chain",
        action="store_true",
        help="NOT recommended for ablation: initialize each next variant from previous best.pt instead of same yolo11n.pt",
    )
    return p.parse_args()


def train_one(model_id, yaml_path, args, init_weights):
    print("\n" + "=" * 90)
    print(f"[{model_id}] Building: {yaml_path.name}")
    print(f"Initial weights: {init_weights}")
    print("=" * 90)

    model = YOLO(str(yaml_path), task="detect")
    if init_weights:
        model.load(init_weights)

    run_name = yaml_path.stem

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        project=args.project,
        name=run_name,
        exist_ok=False,
        cache=args.cache,
        amp=args.amp,

        # Keep these identical across all ablations.
        # If your previous P2 experiment used different values,
        # replace them here with the EXACT old values.
        optimizer="auto",
        cos_lr=True,
        close_mosaic=10,
        mosaic=1.0,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.10,
        scale=0.50,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        plots=True,
        verbose=True,
    )

    # exist_ok=False 时，Ultralytics 若发现同名旧目录会自动附加数字后缀。
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.exists():
        # Ultralytics can auto-increment names if exist_ok=False; here exist_ok=True,
        # so normally this branch is not needed.
        raise FileNotFoundError(f"best.pt not found: {best}")

    return best


def main():
    args = parse_args()
    selected = [x.strip() for x in args.only.split(",") if x.strip()]

    for x in selected:
        if x not in MODELS:
            raise ValueError(f"Unknown model id '{x}'. Available: {list(MODELS)}")

    previous_best = None
    summary = []

    for model_id in selected:
        init_weights = str(previous_best) if (args.resume_chain and previous_best) else args.weights
        best = train_one(model_id, MODELS[model_id], args, init_weights)
        previous_best = best
        summary.append({"id": model_id, "model": MODELS[model_id].name, "best_pt": str(best)})

    out = Path(args.project)
    out.mkdir(parents=True, exist_ok=True)
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nFinished.")
    for row in summary:
        print(f"{row['id']}: {row['best_pt']}")
    print("\nNext: python evaluate_fire_iterations.py --data YOUR_DATA.yaml --project", args.project)


if __name__ == "__main__":
    main()
