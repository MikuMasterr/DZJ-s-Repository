"""已训练模型的独立评估入口。修改 RUN_NAME 后在 PyCharm 运行。"""
from evaluate_experiment import evaluate_and_export


RUN_NAME = "ablation_yolo11n_p2"  # 例如 baseline_yolo11n_fire_640
USE_CUSTOM_MODULES = True  # 基线设为 False；P2、加权融合、DCNv2 均设为 True。


if __name__ == "__main__":
    evaluate_and_export(RUN_NAME, use_custom_modules=USE_CUSTOM_MODULES)
