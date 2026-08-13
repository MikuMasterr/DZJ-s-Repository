"""Copy the unified fire baseline metrics into each split's evaluation folder."""
import csv
from pathlib import Path


ROOT = Path(r"G:\dfire")
RUN_NAME = "baseline_yolo11n_fire_640"
RUN_DIR = ROOT / "runs" / RUN_NAME
MASTER_CSV = RUN_DIR / "evaluation_fire_metrics.csv"


def main() -> None:
    with MASTER_CSV.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))

    for row in rows:
        split = row["split"]
        target_dir = ROOT / "runs" / f"{RUN_NAME}_{split}_fire_eval"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "baseline_metrics.csv"
        with target.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(row)
        print(f"Exported {target}")


if __name__ == "__main__":
    main()
