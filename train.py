"""在 PyCharm 中运行此文件：训练 YOLO11n 基线，并自动导出 train/val/test 的火焰指标。"""
from pathlib import Path

from ultralytics import YOLO

from evaluate_experiment import evaluate_and_export


ROOT = Path(r"G:\dfire")  # 指向桌面“大创\111\D-Fire”的 ASCII 路径映射
DATA = ROOT / "data.yaml"
RUN_NAME = "baseline_yolo11n_fire_640"


def main() -> None:
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(DATA), epochs=100, imgsz=640, batch=-1, device=0,
        # 与 DCNv2 消融实验统一关闭 AMP，保证实验设置一致。
        workers=2, amp=False, patience=40, cos_lr=True, close_mosaic=15,
        save_period=10, project=str(ROOT / "runs"), name=RUN_NAME,
        exist_ok=False, pretrained=True, seed=42,
    )
    # 训练完成后，使用 best.pt 在训练集、验证集、测试集上分别评估火焰类别（class 0）。
    evaluate_and_export(model.trainer.save_dir.name, use_custom_modules=False, experiment_name=RUN_NAME)


if __name__ == "__main__":
    main()
