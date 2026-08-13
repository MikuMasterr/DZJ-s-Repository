# -*- coding: utf-8 -*-
"""Print the important settings from an existing Ultralytics run args.yaml."""

import argparse
from pathlib import Path
import yaml

KEYS = [
    "model", "data", "epochs", "time", "patience", "batch", "imgsz", "optimizer",
    "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_momentum",
    "warmup_bias_lr", "box", "cls", "dfl", "hsv_h", "hsv_s", "hsv_v", "degrees",
    "translate", "scale", "shear", "perspective", "flipud", "fliplr", "bgr", "mosaic",
    "mixup", "copy_paste", "close_mosaic", "seed", "deterministic", "workers", "device",
]

p = argparse.ArgumentParser()
p.add_argument("args_yaml")
a = p.parse_args()
path = Path(a.args_yaml)
with path.open("r", encoding="utf-8") as f:
    d = yaml.safe_load(f) or {}

print(f"Reference: {path}")
for k in KEYS:
    if k in d:
        print(f"{k:20s}: {d[k]}")
