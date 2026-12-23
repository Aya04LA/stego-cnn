"""Localization models (plan section 6b): predict *where* the payload is.

Two models, both ending in one logit per pixel:

* ``DilatedLocalizer``: the plan's baseline. KV filter, conv blocks with no
  downsampling, dilated convolutions to widen the view, 1x1 head.

* ``FalsUNetLite``: adapted from the encoder-decoder idea in El Biach, Iala,
  Laanaya & Minaoui (2021), "Encoder-decoder based convolutional neural
  networks for image forgery detection", Multimedia Tools and Applications,
  https://doi.org/10.1007/s11042-020-10158-3 (Fals-Unet). What we keep:
  a residual (ResNet-style bottleneck 1x1-3x3-1x1) encoder with four stages,
  a decoder of upsample + 3x3 conv + BN + ReLU blocks, each concatenated with
  the symmetric encoder stage, a pixel-wise classifier, and a class-weighted
  cross-entropy (their eq. 1). What we change, and why:
    - no ImageNet-pretrained ResNet50 and no 7x7 stride-2 stem + max-pool:
      the stego signal is a +-1 LSB change that early downsampling and
      natural-image features destroy; we start from fixed SRM high-pass
      filters at full resolution instead;
    - one sigmoid logit + BCE with pos_weight instead of a 2-class softmax
      (mathematically the same weighted cross-entropy);
    - much smaller widths (32..256 instead of 256..2048), grayscale 256x256.
  ``with_image=True`` also gives it the photo itself, as the paper does. Hidden data is
  invisible there, but a pasted or erased region is not.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.filters import srm_stack
from src.models.cnn import KV, Abs


def cbr(i, o, k=3, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU())


class DilatedLocalizer(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.register_buffer("hpf", KV.view(1, 1, 5, 5))
        self.first = nn.Sequential(nn.Conv2d(1, width, 3, padding=1, bias=False), Abs(),
                                   nn.BatchNorm2d(width), nn.ReLU())
        self.body = nn.Sequential(cbr(width, width), cbr(width, width, d=2),
                                  cbr(width, width, d=4), cbr(width, width, d=8),
                                  cbr(width, width, d=1))
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        x = F.conv2d(x, self.hpf, padding=2)
        return self.head(self.body(self.first(x))).squeeze(1)


class Bottleneck(nn.Module):
    """ResNet bottleneck: 1x1 -> 3x3 -> 1x1, identity or projection shortcut."""

    def __init__(self, i, o, stride=1):
        super().__init__()
        m = max(o // 4, 8)
        self.conv = nn.Sequential(
            nn.Conv2d(i, m, 1, bias=False), nn.BatchNorm2d(m), nn.ReLU(),
            nn.Conv2d(m, m, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(m), nn.ReLU(),
            nn.Conv2d(m, o, 1, bias=False), nn.BatchNorm2d(o))
        self.skip = nn.Identity() if (i == o and stride == 1) else nn.Sequential(
            nn.Conv2d(i, o, 1, stride=stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.conv(x) + self.skip(x))


def stage(i, o, n, stride):
    return nn.Sequential(Bottleneck(i, o, stride), *[Bottleneck(o, o) for _ in range(n - 1)])


class Up(nn.Module):
    """Upsample x2, concatenate the symmetric encoder map, 3x3 conv + BN + ReLU."""

    def __init__(self, i, skip, o):
        super().__init__()
        self.conv = nn.Sequential(cbr(i + skip, o), cbr(o, o))

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, s], dim=1))


class FalsUNetLite(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), blocks=(2, 2, 2, 2), truncate=3.0,
                 with_image=False):
        super().__init__()
        self.with_image = with_image  # also show the photo itself, as Fals-Unet does
        bank = torch.from_numpy(srm_stack())
        self.register_buffer("hpf", bank.unsqueeze(1))
        self.truncate = truncate
        w = widths
        self.stem = nn.Sequential(nn.Conv2d(bank.shape[0] + with_image, w[0], 3, padding=1, bias=False),
                                  Abs(), nn.BatchNorm2d(w[0]), nn.ReLU())
        self.res1 = stage(w[0], w[0], blocks[0], 1)   # full resolution
        self.res2 = stage(w[0], w[1], blocks[1], 2)   # 1/2
        self.res3 = stage(w[1], w[2], blocks[2], 2)   # 1/4
        self.res4 = stage(w[2], w[3], blocks[3], 2)   # 1/8
        self.up3 = Up(w[3], w[2], w[2])
        self.up2 = Up(w[2], w[1], w[1])
        self.up1 = Up(w[1], w[0], w[0])
        self.head = nn.Conv2d(w[0], 1, 1)

    def forward(self, x):
        photo = x / 127.5 - 1
        x = torch.clamp(F.conv2d(x, self.hpf, padding=2), -self.truncate, self.truncate)
        if self.with_image:
            x = torch.cat([x, photo], dim=1)
        e1 = self.res1(self.stem(x))
        e2 = self.res2(e1)
        e3 = self.res3(e2)
        e4 = self.res4(e3)
        d = self.up3(e4, e3)
        d = self.up2(d, e2)
        d = self.up1(d, e1)
        return self.head(d).squeeze(1)


LOCALIZERS = {"dilated": DilatedLocalizer, "falsunet": FalsUNetLite}


def weighted_bce(logits, mask, pos_weight):
    """Class-weighted cross-entropy, El Biach et al. eq. (1), sigmoid form."""
    pw = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, mask.float(), pos_weight=pw)
