# -*- coding: utf-8 -*-
"""Run before long training. Checks formulas, gradients and Ultralytics patch compatibility."""

import torch

from fire_iou_losses import (
    assert_ultralytics_compatible,
    ordinary_iou_xyxy,
    ciou_score_xyxy,
    shape_iou_score_xyxy,
    inner_ciou_score_xyxy,
    wiou_v3_loss_xyxy,
    WIoUState,
    install_iou_patch,
    restore_original_iou,
)


def tensor_tests():
    # Valid xyxy pairs with imperfect overlap.
    pred = torch.tensor(
        [[10.0, 10.0, 30.0, 35.0], [50.0, 40.0, 75.0, 70.0]],
        requires_grad=True,
    )
    gt = torch.tensor(
        [[11.0, 12.0, 31.0, 36.0], [47.0, 39.0, 76.0, 73.0]],
    )

    scores = {
        "IoU": ordinary_iou_xyxy(pred, gt),
        "CIoU": ciou_score_xyxy(pred, gt),
        "Shape-IoU": shape_iou_score_xyxy(pred, gt, scale=0.0),
        "Inner-CIoU": inner_ciou_score_xyxy(pred, gt, ratio=0.8),
    }
    wiou = wiou_v3_loss_xyxy(pred, gt, WIoUState(), training=True)

    total = sum((1.0 - v).mean() for v in scores.values()) + wiou.mean()
    total.backward()

    assert torch.isfinite(total), "Non-finite loss"
    assert pred.grad is not None and torch.isfinite(pred.grad).all(), "Invalid gradients"
    for name, x in scores.items():
        assert torch.isfinite(x).all(), f"Non-finite {name}"
    assert torch.isfinite(wiou).all(), "Non-finite WIoU"

    print("Standalone IoU formulas + gradient test: OK")
    for name, x in scores.items():
        print(f"  {name:<12}: {x.detach().flatten().tolist()}")
    print(f"  WIoU-v3 loss: {wiou.detach().flatten().tolist()}")


def ultralytics_test():
    version = assert_ultralytics_compatible()
    print(f"Ultralytics BboxLoss compatibility: OK (version {version})")

    import ultralytics.utils.loss as uloss
    original = uloss.bbox_iou
    for mode in ["wiou", "shape", "inner"]:
        install_iou_patch(mode, verbose=False)
        assert uloss.bbox_iou is not original, f"Patch failed for {mode}"
        restore_original_iou()
        assert uloss.bbox_iou is original, f"Restore failed after {mode}"
    print("Runtime patch/restore test: OK")


if __name__ == "__main__":
    tensor_tests()
    ultralytics_test()
    print("\nAll checks passed. You can start Stage 1 training.")
