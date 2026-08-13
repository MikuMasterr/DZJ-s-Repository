"""在 PyCharm 中运行此文件：训练一个 P2 / 加权融合 / DCNv2 消融模型并导出 Excel。"""
from pathlib import Path

from ultralytics import YOLO

from custom_modules import register_custom_modules
from evaluate_experiment import evaluate_and_export


ROOT = Path(r"G:\dfire")
VARIANT = "p2_bifpn_dcnv2"  # 依次改为：p2、p2_bifpn、p2_bifpn_dcnv2；每次只运行一个。
CONFIGS = {
    "p2": ROOT / "models" / "yolo11n_p2.yaml",
    "p2_bifpn": ROOT / "models" / "yolo11n_p2_bifpn.yaml",
    "p2_bifpn_dcnv2": ROOT / "models" / "yolo11n_p2_bifpn_dcnv2.yaml",
}


def main() -> None:
    if VARIANT not in CONFIGS:
        raise ValueError(f"VARIANT 只能是：{', '.join(CONFIGS)}")
    register_custom_modules()
    run_name = f"ablation_yolo11n_{VARIANT}"
    model = YOLO(str(CONFIGS[VARIANT])).load("yolo11n.pt")
    model.train(
        # DCNv2 + P2 的显存占用明显大于基线；8GB 显存避免使用 batch=-1 自动估计。
        data=str(ROOT / "data.yaml"), epochs=100, imgsz=640, batch=4, device=0,
        workers=4, amp=True,
        patience=40, cos_lr=True, close_mosaic=15,
        save_period=10, project=str(ROOT / "runs"), name=run_name,
        exist_ok=False, pretrained=True, seed=42,
    )
    # Ultralytics may append a number to an existing run directory; use that
    # actual directory for best.pt, but retain the stable experiment name in Excel.
    evaluate_and_export(model.trainer.save_dir.name, use_custom_modules=True, experiment_name=run_name)


if __name__ == "__main__":
    main()
