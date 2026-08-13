# -*- coding: utf-8 -*-
"""
Custom lightweight modules for YOLO11 fire detection experiments.

Modules:
1) CoordAtt  : Coordinate Attention (channel + location aware).
2) DySample  : Dynamic upsampling by learned sampling offsets.
3) SimAM     : Parameter-free attention.

Designed for channel-preserving use in Ultralytics YAML files.
Keep this file in the same project directory when training/validating/loading
custom checkpoints, because checkpoints may reference these Python classes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------
# Activation helpers
# ---------------------------
class HSigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu6 = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu6(x + 3.0) / 6.0


class HSwish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.hsigmoid = HSigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.hsigmoid(x)


# ---------------------------
# 1. Coordinate Attention
# ---------------------------
class CoordAtt(nn.Module):
    """
    Coordinate Attention.
    Args:
        inp (int): input channels. Output channels are unchanged.
        reduction (int): bottleneck reduction ratio.
    """
    def __init__(self, inp, reduction=32):
        super().__init__()
        mip = max(8, inp // reduction)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = HSwish()

        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        x_h = self.pool_h(x)                    # [N,C,H,1]
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # [N,C,W,1]

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))

        return identity * a_h * a_w


# ---------------------------
# 2. SimAM
# ---------------------------
class SimAM(nn.Module):
    """
    SimAM: parameter-free attention.
    Args:
        e_lambda (float): numerical stabilizer / energy regularizer.
    """
    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda
        self.activation = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape
        n = max(h * w - 1, 1)
        x_minus_mu_square = (x - x.mean(dim=(2, 3), keepdim=True)).pow(2)
        denom = 4.0 * (x_minus_mu_square.sum(dim=(2, 3), keepdim=True) / n + self.e_lambda)
        y = x_minus_mu_square / denom + 0.5
        return x * self.activation(y)


# ---------------------------
# 3. DySample
# ---------------------------
def _normal_init(module, mean=0.0, std=1.0, bias=0.0):
    nn.init.normal_(module.weight, mean, std)
    if module.bias is not None:
        nn.init.constant_(module.bias, bias)


def _constant_init(module, val=0.0, bias=0.0):
    nn.init.constant_(module.weight, val)
    if module.bias is not None:
        nn.init.constant_(module.bias, bias)


class DySample(nn.Module):
    """
    Dynamic upsampling with learned sampling offsets.

    Args:
        in_channels (int): channels of the incoming feature map.
        scale (int): upsampling factor, normally 2.
        style (str): "lp" recommended here; "pl" also supported.
        groups (int): grouped sampling.
        dyscope (bool): learn an extra scope gate for offsets.

    Output channels == input channels.
    """
    def __init__(self, in_channels, scale=2, style="lp", groups=4, dyscope=False):
        super().__init__()
        assert style in ("lp", "pl")
        assert in_channels % groups == 0, (
            f"in_channels={in_channels} must be divisible by groups={groups}"
        )
        if style == "pl":
            assert in_channels % (scale ** 2) == 0
            assert (in_channels // (scale ** 2)) % groups == 0

        self.scale = scale
        self.style = style
        self.groups = groups

        conv_in = in_channels // (scale ** 2) if style == "pl" else in_channels
        conv_out = 2 * groups if style == "pl" else 2 * groups * (scale ** 2)

        self.offset = nn.Conv2d(conv_in, conv_out, kernel_size=1)
        _normal_init(self.offset, std=0.001)

        if dyscope:
            self.scope = nn.Conv2d(conv_in, conv_out, kernel_size=1, bias=False)
            _constant_init(self.scope, val=0.0)

        self.register_buffer("init_pos", self._init_pos(), persistent=True)

    def _init_pos(self):
        # Relative sub-pixel centers, e.g. scale=2 -> {-0.25, +0.25}
        h = torch.arange(
            (-self.scale + 1) / 2,
            (self.scale - 1) / 2 + 1,
            dtype=torch.float32,
        ) / self.scale
        grid_y, grid_x = torch.meshgrid(h, h, indexing="ij")
        pos = torch.stack((grid_x, grid_y), dim=0)  # [2,s,s]
        pos = pos.reshape(2, -1)                    # [2,s^2]
        pos = pos.repeat(1, self.groups)            # [2,g*s^2]
        return pos.reshape(1, -1, 1, 1)            # [1,2*g*s^2,1,1]

    def _sample(self, x, offset):
        b, _, h, w = offset.shape
        offset = offset.view(b, 2, -1, h, w)

        # Pixel-center coordinates in (x, y) order.
        coords_h = torch.arange(h, device=x.device, dtype=x.dtype) + 0.5
        coords_w = torch.arange(w, device=x.device, dtype=x.dtype) + 0.5
        grid_y, grid_x = torch.meshgrid(coords_h, coords_w, indexing="ij")
        coords = torch.stack((grid_x, grid_y), dim=0)
        coords = coords.unsqueeze(0).unsqueeze(2)  # [1,2,1,H,W]

        normalizer = torch.tensor([w, h], device=x.device, dtype=x.dtype).view(1, 2, 1, 1, 1)
        coords = 2.0 * (coords + offset) / normalizer - 1.0

        # Rearrange s^2 offsets into a dense (sH, sW) grid.
        coords = F.pixel_shuffle(
            coords.view(b, -1, h, w), self.scale
        ).view(
            b, 2, -1, self.scale * h, self.scale * w
        )
        coords = coords.permute(0, 2, 3, 4, 1).contiguous()
        coords = coords.view(b * self.groups, self.scale * h, self.scale * w, 2)

        x_grouped = x.view(b * self.groups, -1, h, w)
        y = F.grid_sample(
            x_grouped,
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )
        return y.view(b, -1, self.scale * h, self.scale * w)

    def _forward_lp(self, x):
        if hasattr(self, "scope"):
            offset = self.offset(x) * torch.sigmoid(self.scope(x)) * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self._sample(x, offset)

    def _forward_pl(self, x):
        x_ = F.pixel_shuffle(x, self.scale)
        if hasattr(self, "scope"):
            offset = self.offset(x_) * torch.sigmoid(self.scope(x_))
            offset = F.pixel_unshuffle(offset, self.scale) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + self.init_pos
        return self._sample(x, offset)

    def forward(self, x):
        return self._forward_pl(x) if self.style == "pl" else self._forward_lp(x)


def register_ultralytics_modules():
    """
    Register custom classes in ultralytics.nn.tasks global namespace so YAML
    strings like 'CoordAtt', 'DySample', 'SimAM' can be resolved without
    editing site-packages.
    """
    try:
        import ultralytics.nn.tasks as tasks
    except ImportError as e:
        raise ImportError(
            "Ultralytics is not installed in this environment. "
            "Use the SAME environment/version that already ran your baseline."
        ) from e

    tasks.CoordAtt = CoordAtt
    tasks.DySample = DySample
    tasks.SimAM = SimAM
    return tasks
