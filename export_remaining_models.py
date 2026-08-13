"""仅补充导出尚未写入汇总表的 P2+融合 与 P2+融合+DCNv2 结果。"""
from evaluate_experiment import evaluate_and_export


EXPERIMENTS = (
    ("ablation_yolo11n_p2_bifpn", "ablation_yolo11n_p2_bifpn"),
    ("ablation_yolo11n_p2_bifpn_dcnv27", "ablation_yolo11n_p2_bifpn_dcnv2"),
)


if __name__ == "__main__":
    for run_directory, experiment_name in EXPERIMENTS:
        print(f"\\n===== Evaluating: {experiment_name} =====")
        evaluate_and_export(run_directory, use_custom_modules=True, experiment_name=experiment_name)
    print("\\n全部四个模型已导出至：C:\\dfire\\runs\\fire_experiment_results.xlsx")
