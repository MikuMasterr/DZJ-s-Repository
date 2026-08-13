"""统一评估与 Excel 导出模块；所有指标仅统计 D-Fire 的 fire（类别 0）。"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill, Side, Border
from ultralytics import YOLO


ROOT = Path(r"G:\dfire")
DATA = ROOT / "data.yaml"
IMAGE_SIZE = 640
EVAL_BATCH = 16  # 验证必须是正整数，不能使用训练时的 batch=-1。
FIRE_CLASS = 0
SPLITS = ("train", "val", "test")
RESULT_CSV = ROOT / "runs" / "fire_experiment_results.csv"
RESULT_XLSX = ROOT / "runs" / "fire_experiment_results.xlsx"


def _split_image_paths(split: str) -> list[Path]:
    """读取与 data.yaml 相同的数据划分，不重新划分数据。"""
    if split in {"train", "val"}:
        manifest = ROOT / "splits" / f"{split}.txt"
        return [Path(line.strip()) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted((ROOT / "test" / "images").glob("*.*"))


def _label_path(image_path: Path) -> Path:
    # 原始 D-Fire 的 images 与 labels 为同级目录，且标注扩展名固定为 .txt。
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def count_fire_data(split: str) -> tuple[int, int]:
    """返回图片数、火焰实例数；背景图也计入图片数。"""
    images = _split_image_paths(split)
    targets = 0
    for image_path in images:
        label_path = _label_path(image_path)
        if not label_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            fields = line.split()
            if fields and fields[0] == str(FIRE_CLASS):
                targets += 1
    return len(images), targets


def _map75(metrics) -> float:
    """从 COCO AP 序列中取得 IoU=0.75 的 AP；索引 5 对应 0.50、0.55…0.75。"""
    all_ap = metrics.box.all_ap
    return float(all_ap[0, 5])


def _append_csv(rows: list[dict]) -> None:
    RESULT_CSV.parent.mkdir(parents=True, exist_ok=True)
    old_rows: list[dict] = []
    if RESULT_CSV.exists():
        with RESULT_CSV.open("r", encoding="utf-8-sig", newline="") as file:
            old_rows = list(csv.DictReader(file))
    keys = ("experiment", "split", "images", "targets", "precision", "recall", "mAP50", "mAP50_95", "mAP75", "preprocess_ms", "weights", "created_at")
    # 同一实验/同一划分重新评估时覆盖旧行，其他实验结果保留，便于消融比较。
    new_keys = {(row["experiment"], row["split"]) for row in rows}
    all_rows = [row for row in old_rows if (row["experiment"], row["split"]) not in new_keys] + rows
    with RESULT_CSV.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_rows)
    _write_excel(all_rows)


def _write_excel(rows: list[dict]) -> None:
    """将所有已完成的实验汇总为用户截图所需字段的 Excel。"""
    wb = Workbook()
    ws = wb.active
    ws.title = "火焰检测结果"
    headers = ["实验", "数据集", "图片数", "目标数", "Precision(R)", "Recall(R)", "mAP50", "mAP50-95", "mAP75", "预处理(ms)"]
    ws.append(headers)
    for row in rows:
        ws.append([
            row["experiment"], row["split"], int(row["images"]), int(row["targets"]),
            float(row["precision"]), float(row["recall"]), float(row["mAP50"]),
            float(row["mAP50_95"]), float(row["mAP75"]), float(row["preprocess_ms"]),
        ])
    ws.append([])
    ws.append(["说明", "仅统计 fire（D-Fire 类别 0）；Precision/Recall/mAP 均来自 best.pt 的独立评估。"])
    ws.append(["预处理(ms)", "Ultralytics 输出的每张图平均预处理耗时；不含推理、后处理和磁盘读取。"])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:J{len(rows) + 1}"
    ws.row_dimensions[1].height = 24
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.font = Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center")
    thin = Side(style="thin", color="D9E2F3")
    for row in ws.iter_rows(min_row=2, max_row=len(rows) + 1, min_col=1, max_col=10):
        for cell in row:
            cell.border = Border(bottom=thin)
            cell.alignment = Alignment(horizontal="center")
    for col in ("E", "F", "G", "H", "I"):
        for cell in ws[f"{col}2:{col}{len(rows) + 1}"]:
            cell[0].number_format = "0.0000"
    for cell in ws[f"J2:J{len(rows) + 1}"]:
        cell[0].number_format = "0.000"
    ws.conditional_formatting.add(f"G2:I{len(rows) + 1}", ColorScaleRule(start_type="min", start_color="FCE4D6", mid_type="percentile", mid_value=50, mid_color="FFF2CC", end_type="max", end_color="E2F0D9"))
    widths = {"A": 31, "B": 12, "C": 10, "D": 10, "E": 15, "F": 13, "G": 12, "H": 14, "I": 12, "J": 15}
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    ws.column_dimensions["B"].width = 72
    for row_number in (len(rows) + 3, len(rows) + 4):
        ws[f"A{row_number}"].font = Font(bold=True, color="1F4E78")
        ws[f"B{row_number}"].alignment = Alignment(wrap_text=True)
    wb.save(RESULT_XLSX)


def evaluate_and_export(run_name: str, use_custom_modules: bool, experiment_name: str | None = None) -> list[dict]:
    """评估一个已经训练完成的 run，并更新总 CSV/Excel 和该 run 内的 CSV。"""
    if use_custom_modules:
        from custom_modules import register_custom_modules
        register_custom_modules()
    run_dir = ROOT / "runs" / run_name
    experiment_name = experiment_name or run_name
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(f"未找到权重：{weights}。请先完成训练，再运行评估。")
    model = YOLO(str(weights))
    rows = []
    for split in SPLITS:
        image_count, target_count = count_fire_data(split)
        metrics = model.val(
            data=str(DATA), split=split, classes=[FIRE_CLASS], imgsz=IMAGE_SIZE,
            batch=EVAL_BATCH, device=0, workers=4, verbose=False,
            project=str(ROOT / "runs"), name=f"{run_name}_{split}_fire_eval", exist_ok=True,
        )
        rows.append({
            "experiment": experiment_name, "split": split, "images": image_count, "targets": target_count,
            "precision": f"{float(metrics.box.mp):.6f}", "recall": f"{float(metrics.box.mr):.6f}",
            "mAP50": f"{float(metrics.box.map50):.6f}", "mAP50_95": f"{float(metrics.box.map):.6f}",
            "mAP75": f"{_map75(metrics):.6f}", "preprocess_ms": f"{float(metrics.speed['preprocess']):.3f}",
            "weights": str(weights), "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
    with (run_dir / "evaluation_fire_metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    _append_csv(rows)
    print(f"CSV：{RESULT_CSV}")
    print(f"Excel：{RESULT_XLSX}")
    return rows
