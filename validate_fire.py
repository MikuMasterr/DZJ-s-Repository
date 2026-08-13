"""Evaluate the trained model on D-Fire flame labels only (class 0)."""
from pathlib import Path
from ultralytics import YOLO


ROOT = Path(r"G:\dfire")
WEIGHTS = ROOT / "runs" / "dfire_yolo11n_fire_quick" / "weights" / "best.pt"


def main() -> None:
    model = YOLO(str(WEIGHTS))
    metrics = model.val(
        data=str(ROOT / "data_quick.yaml"),
        split="val",
        classes=[0],  # D-Fire: 0=fire, 1=smoke
        imgsz=640,
        batch=8,
        device=0,
        project=str(ROOT / "runs"),
        name="dfire_fire_only_validation",
        exist_ok=True,
    )
    print(f"Fire-only mAP50: {metrics.box.map50:.4f}")
    print(f"Fire-only mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
