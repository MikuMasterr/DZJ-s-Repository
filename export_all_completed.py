"""补充评估已完成的四个 D-Fire 实验，并更新统一 Excel 汇总表。"""
from evaluate_experiment import evaluate_and_export


EXPERIMENTS = (
    ("baseline_yolo11n_fire_640", "baseline_yolo11n_fire_640", False),
    ("ablation_yolo11n_p2", "ablation_yolo11n_p2", True),
    ("ablation_yolo11n_p2_bifpn", "ablation_yolo11n_p2_bifpn", True),
    # 第三项实际目录有自动编号；Excel 中仍使用稳定的实验名称。
    ("ablation_yolo11n_p2_bifpn_dcnv27", "ablation_yolo11n_p2_bifpn_dcnv2", True),
)


if __name__ == "__main__":
    for run_directory, experiment_name, uses_custom_modules in EXPERIMENTS:
        print(f"\\n===== Evaluating: {experiment_name} =====")
        evaluate_and_export(
            run_directory,
            use_custom_modules=uses_custom_modules,
            experiment_name=experiment_name,
        )
    print("\\n全部模型已导出至：C:\\dfire\\runs\\fire_experiment_results.xlsx")
