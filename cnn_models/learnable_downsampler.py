"""
Learnable (invertible-style) downsampler for the "efficient low-res training" experiment.

Idea (see CLAUDE.md thesis reframe): instead of feeding the upscaler CNN a plain
anti-aliased low-pass LR (which *discards* high frequencies), learn a downsampling
operator that deliberately *encodes* recoverable high-frequency content into the LR
samples, so the downstream v2 upscaler can reconstruct HR more faithfully.

Design constraints that keep the experiment honest:
- Output is a 3-channel image at LR resolution (H/scale, W/scale), so it is a
  DROP-IN replacement for `downsample(hr)` and requires NO change to cnn_model_v2.
- The LR is a *residual on the plain area-downsampled base* (`base_lr + residual`),
  and the residual head is zero-initialised, so the module starts life as an exact
  no-op (== plain downsample) and only learns to deviate. This mirrors v2's own
  "residual on bicubic, zero-init tail" philosophy.
- Because it can drift away from a plausible LR (i.e. one the Gaussians could
  actually render), the training harness ALSO measures LR fidelity vs the plain LR.
  A big reconstruction gain that comes with a big LR drift = autoencoder cheating,
  not a usable downsampler.

The body sees the *full* HR content losslessly via PixelUnshuffle (the exact inverse
of PixelShuffle: it packs each scale x scale HR neighbourhood into channels on the LR
grid), so it has all the information needed to choose what to fold into the LR.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        y = self.act(self.conv1(x))
        y = self.conv2(y)
        return self.act(x + y)


class LearnableDownsampler(nn.Module):
    """HR [B,3,H,W] -> LR [B,3,H/scale,W/scale], as a learned residual on the plain LR."""

    def __init__(self, scale=4, hidden=32, n_blocks=2, base_mode="area"):
        super().__init__()
        self.scale = scale
        self.base_mode = base_mode

        self.unshuffle = nn.PixelUnshuffle(scale)          # [B, 3*s^2, H/s, W/s], lossless
        self.head = nn.Conv2d(3 * scale * scale, hidden, 3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.body = nn.Sequential(*[_ResBlock(hidden) for _ in range(n_blocks)])
        self.tail = nn.Conv2d(hidden, 3, 3, padding=1)     # -> residual on base LR

        # start as an exact no-op: LR == plain downsample
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def _base_lr(self, hr):
        h, w = hr.shape[-2:]
        size = (h // self.scale, w // self.scale)
        if self.base_mode == "area":
            return F.interpolate(hr, size=size, mode="area")
        return F.interpolate(hr, size=size, mode="bilinear", align_corners=False)

    def forward(self, hr):
        base = self._base_lr(hr)
        feat = self.act(self.head(self.unshuffle(hr)))
        feat = self.body(feat)
        residual = self.tail(feat)
        lr = (base + residual).clamp(0.0, 1.0)             # keep it a valid image
        return lr
