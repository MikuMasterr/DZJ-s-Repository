# -*- coding: utf-8 -*-
"""
Progressive fire-detection experiments on the user's EXISTING P2+BiFPN architecture.

Stage 1 (same 640 input by default):
E0 CIoU control
E1 WIoU-v3
E2 Shape-IoU
E3 Inner-CIoU

Stage 2:
Automatically choose the best Stage-1 model by validation mAP50-95, then retrain
that SAME loss at 800 and 960 (E4/E5).

Best practice: pass --reference-args to the args.yaml saved by the OLD best
P2+BiFPN run. This script will inherit its optimizer/augmentation/epochs/etc.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

from fire_iou_losses import assert_ultralytics_compatible, install_iou_patch, restore_original_iou


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 必须注册已有 P2+BiFPN YAML 使用的 WeightedConcat，不能重新造一份结构。
from custom_modules import register_custom_modules  # noqa: E402
register_custom_modules()

DEFAULT_REFERENCE_ARGS = PROJECT_ROOT / "runs" / "ablation_yolo11n_p2_bifpn" / "args.yaml"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "yolo11n_p2_bifpn.yaml"
DEFAULT_DATA = PROJECT_ROOT / "data.yaml"

# Keys that should NOT be blindly copied from an old Ultralytics args.yaml.
EXCLUDE_REFERENCE_KEYS = {
    "task", "mode", "model", "data", "project", "name", "exist_ok", "resume",
    "pretrained", "source", "save_dir", "format", "tracker", "split",
    "show", "save", "save_txt", "save_conf", "save_crop", "show_labels",
    "show_conf", "vid_stride", "stream_buffer", "visualize", "augment",
    "agnostic_nms", "classes", "retina_masks", "embed",
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_from_reference(args):
    ref = {}
    if args.reference_args:
        ref = load_yaml(args.reference_args)
        # 旧实验生成于 C:\dfire 映射路径；迁移后统一使用 G:\dfire。
        for key in ("model", "data"):
            if isinstance(ref.get(key), str):
                ref[key] = ref[key].replace("C:\\dfire", "G:\\dfire").replace("C:/dfire", "G:/dfire")
        print(f"[Reference] Loaded {args.reference_args}")

    if not args.model:
        model_from_ref = ref.get("model")
        if model_from_ref:
            args.model = str(model_from_ref)
    if not args.data:
        data_from_ref = ref.get("data")
        if data_from_ref:
            args.data = str(data_from_ref)

    if not args.model:
        raise ValueError(
            "Missing --model. Point it to the EXACT P2+BiFPN YAML used by your current best run, "
            "or provide --reference-args whose 'model:' field still points to that YAML."
        )
    if not args.data:
        raise ValueError("Missing --data and no data path was found in --reference-args.")

    # If the reference used a relative YAML and it no longer resolves from cwd,
    # also try relative to args.yaml's run directory.
    model_path = Path(str(args.model))
    if model_path.suffix.lower() in {".yaml", ".yml"} and not model_path.exists() and args.reference_args:
        alt = Path(args.reference_args).resolve().parent / model_path
        if alt.exists():
            args.model = str(alt)

    return ref


def reference_train_kwargs(ref: dict, args) -> dict:
    out = {}
    for k, v in ref.items():
        if k in EXCLUDE_REFERENCE_KEYS:
            continue
        # Avoid copying null/unsupported non-training values.
        if v is not None:
            out[k] = v

    # Explicit CLI values override the reference.
    overrides = {
        "epochs": args.epochs,
        "batch": args.batch,
        "workers": args.workers,
        "device": args.device,
        "seed": args.seed,
        "patience": args.patience,
    }
    for k, v in overrides.items():
        if v is not None:
            out[k] = v

    # Scientific-comparison safeguards.
    out["seed"] = int(out.get("seed", 42))
    out["deterministic"] = True
    out["project"] = str(Path(args.project).resolve())
    # 重新运行时保留既有实验目录，Ultralytics 会自动添加编号后缀。
    out["exist_ok"] = False
    out["plots"] = True
    out["verbose"] = True

    # Remove keys that frequently cause old-version/new-version incompatibility.
    for k in ["save_dir", "rect", "resume"]:
        out.pop(k, None)
    return out


def build_fresh_model(model_yaml: str, weights: str, seed: int):
    seed_everything(seed)
    from ultralytics import YOLO

    if Path(model_yaml).suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(
            "For fair loss ablation, --model must be the architecture YAML, not an already-trained best.pt. "
            "Use the exact P2+BiFPN YAML from your old run."
        )
    model = YOLO(model_yaml, task="detect")
    if weights and str(weights).lower() not in {"none", "false", "0"}:
        model.load(weights)
    return model


def val_map5095(best_pt: Path, data: str, imgsz: int, batch, device) -> dict:
    from ultralytics import YOLO
    # Training uses batch=-1 for AutoBatch, but Ultralytics validation requires
    # a positive integer. Keep evaluation stable and independent of AutoBatch.
    eval_batch = int(batch) if isinstance(batch, (int, float)) and int(batch) > 0 else 16
    model = YOLO(str(best_pt))
    metrics = model.val(
        data=data,
        split="val",
        imgsz=imgsz,
        batch=eval_batch,
        device=device,
        plots=True,
        verbose=False,
    )
    box = metrics.box
    result = {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
    }
    try:
        result["mAP75"] = float(box.all_ap[:, 5].mean())
    except Exception:
        result["mAP75"] = float("nan")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def train_one(exp_id: str, loss_name: str, imgsz: int, args, base_kwargs: dict) -> dict:
    print("\n" + "=" * 100)
    print(f"{exp_id}: loss={loss_name}, imgsz={imgsz}")
    print("=" * 100)

    install_iou_patch(
        loss_name,
        shape_scale=args.shape_scale,
        inner_ratio=args.inner_ratio,
        wiou_momentum=args.wiou_momentum,
        wiou_alpha=args.wiou_alpha,
        wiou_delta=args.wiou_delta,
    )

    seed = int(base_kwargs.get("seed", args.seed or 42))
    model = build_fresh_model(args.model, args.weights, seed)

    run_name = f"{exp_id}_{loss_name}_img{imgsz}"
    kwargs = dict(base_kwargs)
    kwargs.update({
        "data": args.data,
        "imgsz": imgsz,
        "name": run_name,
    })

    # Defensive removal: these are supplied positionally/structurally elsewhere.
    kwargs.pop("model", None)
    kwargs.pop("pretrained", None)

    model.train(**kwargs)

    run_dir = Path(model.trainer.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training finished but best.pt was not found: {best_pt}")

    print(f"[Training complete] best.pt saved: {best_pt}")
    # This extra validation selects the Stage-1 winner. It is deliberately
    # separated from training so a completed checkpoint remains reusable if
    # evaluation is interrupted by Windows/PyCharm.
    metrics = val_map5095(best_pt, args.data, imgsz, kwargs.get("batch", 16), kwargs.get("device", "0"))
    result = {
        "experiment": exp_id,
        "loss": loss_name,
        "imgsz": imgsz,
        "run_dir": str(run_dir),
        "best_pt": str(best_pt),
        **metrics,
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    restore_original_iou()
    return result


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reference-args", type=str, default=str(DEFAULT_REFERENCE_ARGS),
                   help="args.yaml from your previous BEST P2+BiFPN run. Strongly recommended.")
    p.add_argument("--model", type=str, default=str(DEFAULT_MODEL),
                   help="EXACT current P2+BiFPN architecture YAML. May be read from reference args.yaml.")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--weights", type=str, default=str(PROJECT_ROOT / "yolo11n.pt"),
                   help="Same pretrained start for every experiment.")
    p.add_argument("--project", type=str, default=str(PROJECT_ROOT / "runs_fire_loss_iterations"))
    p.add_argument("--stage", choices=["loss", "resolution", "all"], default="loss")
    p.add_argument(
        "--loss-experiments", type=str, default="E0,E1,E2,E3",
        help="loss-stage experiment IDs to run, e.g. E1,E2,E3; default: E0,E1,E2,E3",
    )

    # Optional overrides. Leave None to inherit from old args.yaml.
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)

    p.add_argument("--base-imgsz", type=int, default=640)
    p.add_argument("--resolution-sizes", type=int, nargs="+", default=[800, 960])
    p.add_argument("--best-loss", choices=["auto", "ciou", "wiou", "shape", "inner"], default="auto")

    p.add_argument("--shape-scale", type=float, default=0.0)
    p.add_argument("--inner-ratio", type=float, default=0.80)
    p.add_argument("--wiou-momentum", type=float, default=1e-2)
    p.add_argument("--wiou-alpha", type=float, default=1.7)
    p.add_argument("--wiou-delta", type=float, default=2.7)
    return p.parse_args()


def save_summary(project: Path, rows: list[dict]):
    project.mkdir(parents=True, exist_ok=True)
    out = project / "stage_summary.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary: {out}")


def main():
    args = parse_args()
    version = assert_ultralytics_compatible()
    print(f"Ultralytics version: {version}")

    ref = resolve_from_reference(args)
    base_kwargs = reference_train_kwargs(ref, args)

    # Fallbacks only when no reference value/CLI override exists.
    base_kwargs.setdefault("epochs", 150)
    base_kwargs.setdefault("batch", 16)
    base_kwargs.setdefault("workers", 8)
    base_kwargs.setdefault("device", "0")
    base_kwargs.setdefault("seed", 42)
    base_kwargs.setdefault("patience", 40)

    project = Path(args.project).resolve()
    print(f"Architecture: {args.model}")
    print(f"Dataset:      {args.data}")
    print(f"Weights:      {args.weights}")
    print(f"Project:      {project}")
    if ref:
        print("Training settings are inherited from the reference args.yaml unless explicitly overridden.")
    else:
        print("WARNING: no --reference-args supplied. Make sure the defaults match your old P2+BiFPN experiment.")

    rows = []

    if args.stage in {"loss", "all"}:
        loss_plan = [
            ("E0", "ciou"),
            ("E1", "wiou"),
            ("E2", "shape"),
            ("E3", "inner"),
        ]
        selected_loss_experiments = [x.strip().upper() for x in args.loss_experiments.split(",") if x.strip()]
        valid_loss_experiments = {exp_id for exp_id, _ in loss_plan}
        unknown = set(selected_loss_experiments) - valid_loss_experiments
        if unknown:
            raise ValueError(f"Unknown --loss-experiments: {sorted(unknown)}; choose from {sorted(valid_loss_experiments)}")
        for exp_id, loss_name in loss_plan:
            if exp_id not in selected_loss_experiments:
                continue
            rows.append(train_one(exp_id, loss_name, args.base_imgsz, args, base_kwargs))
            save_summary(project, rows)

    winner_loss = args.best_loss
    if args.stage in {"resolution", "all"}:
        if winner_loss == "auto":
            # If this invocation did not run stage 1, reuse an existing stage summary.
            source_rows = rows
            summary_path = project / "stage_summary.json"
            if not source_rows and summary_path.exists():
                source_rows = json.loads(summary_path.read_text(encoding="utf-8"))
            stage1 = [r for r in source_rows if r.get("experiment") in {"E0", "E1", "E2", "E3"}]
            if not stage1:
                raise RuntimeError(
                    "--best-loss auto needs Stage-1 results. Run --stage loss first, or specify --best-loss shape/wiou/inner/ciou."
                )
            winner = max(stage1, key=lambda r: float(r["mAP50-95"]))
            winner_loss = winner["loss"]
            print(f"\nAutomatic Stage-1 winner: {winner_loss} (val mAP50-95={winner['mAP50-95']:.4f})")

        # If rows are empty because stage=resolution, preserve old summary rows.
        if not rows and (project / "stage_summary.json").exists():
            rows = json.loads((project / "stage_summary.json").read_text(encoding="utf-8"))

        for idx, size in enumerate(args.resolution_sizes, start=4):
            rows.append(train_one(f"E{idx}", winner_loss, int(size), args, base_kwargs))
            save_summary(project, rows)

    restore_original_iou()
    print("\nAll requested experiments finished.")
    print("Next run: python evaluate_fire_loss_iterations.py --project", project, "--data", args.data, "--split test")


if __name__ == "__main__":
    main()
