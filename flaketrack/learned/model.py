"""Prompted flake segmenter: a small U-Net run on the GPU.

Input  : a 256x256 BGR crop around where the flake is expected, plus one
         prompt channel - either a Gaussian dot at the user's click, or the
         flake's outline carried over from the previous frame.
Output : per-pixel logit that the pixel belongs to THAT flake (not just any
         flake - the prompt says which one).

Pre-processing happens on the GPU inside the model, so the CPU only crops:
  * colour, normalised by the crop's own mean/std per channel, and
  * local contrast  I / blur(I) - 1, amplified x10 - the same quantity the
    classical tracker thresholds (flaketrack/preprocess.py). It makes a 2%
    flake as visible to the first layer as a 20% one.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = int(3 * sigma)
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gauss_kernel(sigma, x.device)
    c = x.shape[1]
    r = k.numel() // 2
    x = F.pad(x, (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def preprocess(img_u8: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
    """img_u8: (B,3,H,W) uint8 or float 0-255; prompt: (B,1,H,W) 0-1."""
    x = img_u8.float() / 255.0
    mean = x.mean((2, 3), keepdim=True)
    std = x.std((2, 3), keepdim=True).clamp_min(0.02)
    colour = (x - mean) / std
    # Background estimate on a 1/4 copy (sigma 32 px at full crop scale).
    small = F.avg_pool2d(x, 4)
    bg = F.interpolate(blur(small, 8.0), size=x.shape[-2:], mode="bilinear", align_corners=False)
    local = ((x + 0.01) / (bg + 0.01) - 1).mul(10).clamp(-5, 5)
    return torch.cat([colour, local, prompt * 2 - 1], 1)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class FlakeUNet(nn.Module):
    def __init__(self, cin: int = 7, widths=(16, 32, 64, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList()
        c = cin
        for w in widths:
            self.enc.append(Block(c, w))
            c = w
        self.dec = nn.ModuleList()
        for w_skip in reversed(widths[:-1]):
            self.dec.append(Block(c + w_skip, w_skip))
            c = w_skip
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, img_u8: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        x = preprocess(img_u8, prompt)
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        skips.pop()
        for blk in self.dec:
            s = skips.pop()
            x = blk(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return self.head(x)


def load(path: str, device: str = "cuda") -> FlakeUNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = FlakeUNet(**ck.get("arch", {}))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()
