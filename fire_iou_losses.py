# -*- coding: utf-8 -*-
"""
Fire-detection IoU loss experiments for Ultralytics YOLO11.

This module does NOT edit site-packages. Instead, it monkey-patches the
`bbox_iou` reference used by `ultralytics.utils.loss.BboxLoss` at runtime.
The TaskAlignedAssigner and inference code are not changed.

Implemented regression scores:
- CIoU       : Ultralytics original implementation (control)
- WIoU-v3    : Wise-IoU with dynamic non-monotonic focusing
- Shape-IoU  : author's public formulation
- Inner-CIoU : author's public Inner-IoU + CIoU formulation

Primary references:
Wise-IoU:  https://arxiv.org/abs/2301.10051
Shape-IoU: https://arxiv.org/abs/2312.17663
Inner-IoU: https://arxiv.org/abs/2311.02877
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from typing import Callable, Optional

import torch


_EPS = 1e-7
_ORIGINAL_BBOX_IOU: Optional[Callable] = None
_ACTIVE_MODE = "ciou"


@dataclass
class WIoUState:
    momentum: float = 1e-2
    alpha: float = 1.7
    delta: float = 2.7
    iou_mean: Optional[torch.Tensor] = None

    def reset(self):
        self.iou_mean = None

    def update(self, iou_loss: torch.Tensor):
        mean_now = iou_loss.detach().mean()
        if self.iou_mean is None or self.iou_mean.device != iou_loss.device:
            self.iou_mean = torch.ones((), device=iou_loss.device, dtype=iou_loss.dtype)
        else:
            self.iou_mean = self.iou_mean.to(dtype=iou_loss.dtype)
        with torch.no_grad():
            self.iou_mean.mul_(1.0 - self.momentum)
            self.iou_mean.add_(self.momentum * mean_now)


_WIOU_STATE = WIoUState()


@dataclass
class LossConfig:
    mode: str = "ciou"
    shape_scale: float = 0.0
    inner_ratio: float = 0.80
    wiou_momentum: float = 1e-2
    wiou_alpha: float = 1.7
    wiou_delta: float = 2.7


_ACTIVE_CONFIG = LossConfig()


def _xywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    x, y, w, h = box.chunk(4, -1)
    return torch.cat((x - w / 2, y - h / 2, x + w / 2, y + h / 2), dim=-1)


def _sanitize_xyxy(box: torch.Tensor, eps: float = _EPS):
    x1, y1, x2, y2 = box.chunk(4, -1)
    # Width/height are clamped only in denominators/areas. Coordinates themselves
    # remain differentiable and unchanged.
    w = (x2 - x1).clamp(min=eps)
    h = (y2 - y1).clamp(min=eps)
    return x1, y1, x2, y2, w, h


def ordinary_iou_xyxy(box1: torch.Tensor, box2: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    b1_x1, b1_y1, b1_x2, b1_y2, w1, h1 = _sanitize_xyxy(box1, eps)
    b2_x1, b2_y1, b2_x2, b2_y2, w2, h2 = _sanitize_xyxy(box2, eps)

    inter_w = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp(min=0)
    inter_h = (torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1)).clamp(min=0)
    inter = inter_w * inter_h
    union = w1 * h1 + w2 * h2 - inter + eps
    return inter / union


def ciou_score_xyxy(box1: torch.Tensor, box2: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """CIoU metric (larger is better), compatible with 1-score regression loss."""
    b1_x1, b1_y1, b1_x2, b1_y2, w1, h1 = _sanitize_xyxy(box1, eps)
    b2_x1, b2_y1, b2_x2, b2_y2, w2, h2 = _sanitize_xyxy(box2, eps)
    iou = ordinary_iou_xyxy(box1, box2, eps)

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps

    c1x = (b1_x1 + b1_x2) / 2
    c1y = (b1_y1 + b1_y2) / 2
    c2x = (b2_x1 + b2_x2) / 2
    c2y = (b2_y1 + b2_y2) / 2
    rho2 = (c2x - c1x).pow(2) + (c2y - c1y).pow(2)

    v = (4.0 / math.pi**2) * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)
    with torch.no_grad():
        alpha = v / (v - iou + 1.0 + eps)
    return iou - (rho2 / c2 + alpha * v)


def shape_iou_score_xyxy(
    box1: torch.Tensor,
    box2: torch.Tensor,
    scale: float = 0.0,
    eps: float = _EPS,
) -> torch.Tensor:
    """Shape-IoU score ported from the authors' public implementation."""
    b1_x1, b1_y1, b1_x2, b1_y2, w1, h1 = _sanitize_xyxy(box1, eps)
    b2_x1, b2_y1, b2_x2, b2_y2, w2, h2 = _sanitize_xyxy(box2, eps)
    iou = ordinary_iou_xyxy(box1, box2, eps)

    w2s = torch.pow(w2, scale)
    h2s = torch.pow(h2, scale)
    denom = w2s + h2s + eps
    ww = 2.0 * w2s / denom
    hh = 2.0 * h2s / denom

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps

    center_distance_x = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2)) / 4.0
    center_distance_y = ((b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4.0
    center_distance = hh * center_distance_x + ww * center_distance_y
    distance = center_distance / c2

    omega_w = hh * torch.abs(w1 - w2) / torch.maximum(w1, w2).clamp(min=eps)
    omega_h = ww * torch.abs(h1 - h2) / torch.maximum(h1, h2).clamp(min=eps)
    shape_cost = torch.pow(1.0 - torch.exp(-omega_w), 4) + torch.pow(1.0 - torch.exp(-omega_h), 4)

    return iou - distance - 0.5 * shape_cost


def inner_ciou_score_xyxy(
    box1: torch.Tensor,
    box2: torch.Tensor,
    ratio: float = 0.80,
    eps: float = _EPS,
) -> torch.Tensor:
    """
    Inner-CIoU score from the authors' public formulation.

    ratio < 1 creates smaller auxiliary boxes. We default to 0.80 because the
    current fire detector already has high mAP50 and the next target is tighter
    localization (mAP75/mAP50-95). Treat ratio as an experiment hyperparameter.
    """
    if ratio <= 0:
        raise ValueError("Inner-IoU ratio must be > 0")

    b1_x1, b1_y1, b1_x2, b1_y2, w1, h1 = _sanitize_xyxy(box1, eps)
    b2_x1, b2_y1, b2_x2, b2_y2, w2, h2 = _sanitize_xyxy(box2, eps)

    c1x = (b1_x1 + b1_x2) / 2
    c1y = (b1_y1 + b1_y2) / 2
    c2x = (b2_x1 + b2_x2) / 2
    c2y = (b2_y1 + b2_y2) / 2

    hw1 = (w1 * ratio) / 2.0
    hh1 = (h1 * ratio) / 2.0
    hw2 = (w2 * ratio) / 2.0
    hh2 = (h2 * ratio) / 2.0

    ib1_x1, ib1_x2 = c1x - hw1, c1x + hw1
    ib1_y1, ib1_y2 = c1y - hh1, c1y + hh1
    ib2_x1, ib2_x2 = c2x - hw2, c2x + hw2
    ib2_y1, ib2_y2 = c2y - hh2, c2y + hh2

    inner_inter = (
        (torch.minimum(ib1_x2, ib2_x2) - torch.maximum(ib1_x1, ib2_x1)).clamp(min=0)
        * (torch.minimum(ib1_y2, ib2_y2) - torch.maximum(ib1_y1, ib2_y1)).clamp(min=0)
    )
    inner_union = (w1 * ratio) * (h1 * ratio) + (w2 * ratio) * (h2 * ratio) - inner_inter + eps
    inner_iou = inner_inter / inner_union

    # CIoU regularization uses the original boxes, matching the author's code.
    ordinary_iou = ordinary_iou_xyxy(box1, box2, eps)
    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    cdiag2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = (c2x - c1x).pow(2) + (c2y - c1y).pow(2)
    v = (4.0 / math.pi**2) * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)
    with torch.no_grad():
        alpha = v / (v - ordinary_iou + 1.0 + eps)

    return inner_iou - (rho2 / cdiag2 + alpha * v)


def wiou_v3_loss_xyxy(
    box1: torch.Tensor,
    box2: torch.Tensor,
    state: WIoUState = _WIOU_STATE,
    training: bool = True,
    eps: float = _EPS,
) -> torch.Tensor:
    """Wise-IoU v3 loss (smaller is better) with dynamic non-monotonic focusing."""
    b1_x1, b1_y1, b1_x2, b1_y2, _, _ = _sanitize_xyxy(box1, eps)
    b2_x1, b2_y1, b2_x2, b2_y2, _, _ = _sanitize_xyxy(box2, eps)

    iou = ordinary_iou_xyxy(box1, box2, eps)
    iou_loss = 1.0 - iou

    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    cdiag2 = (cw.pow(2) + ch.pow(2)).clamp(min=eps)

    c1x = (b1_x1 + b1_x2) / 2
    c1y = (b1_y1 + b1_y2) / 2
    c2x = (b2_x1 + b2_x2) / 2
    c2y = (b2_y1 + b2_y2) / 2
    rho2 = (c2x - c1x).pow(2) + (c2y - c1y).pow(2)

    # WIoU-v1 distance attention. Detaching cdiag2 follows the author's implementation.
    distance_attention = torch.exp(rho2 / cdiag2.detach())
    raw_loss = distance_attention * iou_loss

    if training:
        state.update(iou_loss)
    elif state.iou_mean is None or state.iou_mean.device != iou_loss.device:
        state.iou_mean = torch.ones((), device=iou_loss.device, dtype=iou_loss.dtype)

    mean = state.iou_mean.detach().clamp(min=eps)
    beta = iou_loss.detach() / mean
    divisor = state.delta * torch.pow(torch.as_tensor(state.alpha, device=beta.device, dtype=beta.dtype), beta - state.delta)
    focusing = beta / divisor.clamp(min=eps)
    return raw_loss * focusing


def get_custom_score(box1_xyxy: torch.Tensor, box2_xyxy: torch.Tensor) -> torch.Tensor:
    mode = _ACTIVE_CONFIG.mode
    if mode == "shape":
        return shape_iou_score_xyxy(box1_xyxy, box2_xyxy, scale=_ACTIVE_CONFIG.shape_scale)
    if mode == "inner":
        return inner_ciou_score_xyxy(box1_xyxy, box2_xyxy, ratio=_ACTIVE_CONFIG.inner_ratio)
    if mode == "wiou":
        loss = wiou_v3_loss_xyxy(box1_xyxy, box2_xyxy, _WIOU_STATE, training=True)
        # Ultralytics BboxLoss computes (1 - returned_score). Return a pseudo-score
        # so the resulting regression term is exactly the WIoU-v3 loss.
        return 1.0 - loss
    return ciou_score_xyxy(box1_xyxy, box2_xyxy)


def assert_ultralytics_compatible() -> str:
    """Fail early if the installed Ultralytics BboxLoss no longer calls bbox_iou."""
    try:
        import ultralytics
        import ultralytics.utils.loss as uloss
    except ImportError as e:
        raise ImportError(
            "Ultralytics is not installed. Run this inside the SAME environment used for your existing YOLO11 experiments."
        ) from e

    src = inspect.getsource(uloss.BboxLoss.forward)
    if "bbox_iou" not in src:
        raise RuntimeError(
            "This Ultralytics version changed BboxLoss.forward and no longer calls bbox_iou. "
            "Do not train: the runtime loss patch would not be applied."
        )
    return getattr(ultralytics, "__version__", "unknown")


def install_iou_patch(
    mode: str,
    *,
    shape_scale: float = 0.0,
    inner_ratio: float = 0.80,
    wiou_momentum: float = 1e-2,
    wiou_alpha: float = 1.7,
    wiou_delta: float = 2.7,
    verbose: bool = True,
):
    """
    Install a runtime regression-loss patch.

    mode: ciou | wiou | shape | inner
    """
    global _ORIGINAL_BBOX_IOU, _ACTIVE_MODE, _ACTIVE_CONFIG

    mode = mode.lower().strip()
    if mode not in {"ciou", "wiou", "shape", "inner"}:
        raise ValueError(f"Unknown loss mode: {mode}")

    import ultralytics.utils.loss as uloss

    if _ORIGINAL_BBOX_IOU is None:
        _ORIGINAL_BBOX_IOU = uloss.bbox_iou

    _ACTIVE_MODE = mode
    _ACTIVE_CONFIG = LossConfig(
        mode=mode,
        shape_scale=float(shape_scale),
        inner_ratio=float(inner_ratio),
        wiou_momentum=float(wiou_momentum),
        wiou_alpha=float(wiou_alpha),
        wiou_delta=float(wiou_delta),
    )
    _WIOU_STATE.momentum = float(wiou_momentum)
    _WIOU_STATE.alpha = float(wiou_alpha)
    _WIOU_STATE.delta = float(wiou_delta)
    _WIOU_STATE.reset()

    if mode == "ciou":
        uloss.bbox_iou = _ORIGINAL_BBOX_IOU
        if verbose:
            print("[FireIoU] Restored Ultralytics original CIoU.")
        return

    original = _ORIGINAL_BBOX_IOU

    def patched_bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7, *args, **kwargs):
        # Intercept only the CIoU call used by detection BboxLoss.
        # Other callers/IoU modes are forwarded untouched.
        if CIoU and not GIoU and not DIoU:
            b1 = _xywh_to_xyxy(box1) if xywh else box1
            b2 = _xywh_to_xyxy(box2) if xywh else box2
            return get_custom_score(b1, b2)
        return original(box1, box2, xywh=xywh, GIoU=GIoU, DIoU=DIoU, CIoU=CIoU, eps=eps, *args, **kwargs)

    uloss.bbox_iou = patched_bbox_iou
    if verbose:
        extra = ""
        if mode == "shape":
            extra = f" scale={shape_scale}"
        elif mode == "inner":
            extra = f" ratio={inner_ratio}"
        elif mode == "wiou":
            extra = f" alpha={wiou_alpha} delta={wiou_delta} momentum={wiou_momentum}"
        print(f"[FireIoU] Installed {mode.upper()} runtime patch.{extra}")


def restore_original_iou(verbose: bool = False):
    global _ORIGINAL_BBOX_IOU, _ACTIVE_MODE
    if _ORIGINAL_BBOX_IOU is None:
        return
    import ultralytics.utils.loss as uloss
    uloss.bbox_iou = _ORIGINAL_BBOX_IOU
    _ACTIVE_MODE = "ciou"
    if verbose:
        print("[FireIoU] Restored original bbox_iou.")
