"""CNN detectors A0, A1, A2 (plan section 6).

| A0 | plain CNN on raw pixels (expected near chance: the comparison point) |
| A1 | fixed KV high-pass layer in front                                    |
| A2 | fixed SRM bank (7 filters) + residual blocks, no pooling early       |

All models take x: (B, 1, H, W) with values 0..255 (never divide by 255
before the high-pass filter) and return one logit per image.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.filters import KV as KV_NP
from src.filters import srm_stack

KV = torch.from_numpy(KV_NP.copy())


class Abs(nn.Module):
    def forward(self, x):
        return x.abs()


def block(i, o, pool=True):
    layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    if pool:
        layers.append(nn.AvgPool2d(3, stride=2, padding=1))
    return nn.Sequential(*layers)


class PlainCNN(nn.Module):
    """A0: same body as A1 but no high-pass filter; pixels scaled to [0, 1]."""

    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(16), nn.ReLU())
        self.body = nn.Sequential(block(16, 16, pool=False), block(16, 32), block(32, 64),
                                  block(64, 128), block(128, 128))
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        x = self.body(self.first(x / 255.0))
        return self.head(x.mean(dim=(2, 3))).squeeze(1)


class StegoCNN(nn.Module):
    """A1: fixed KV filter, then a Xu-Net-like body with Abs in the first layer."""

    def __init__(self):
        super().__init__()
        self.register_buffer("hpf", KV.view(1, 1, 5, 5))
        self.first = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1, bias=False), Abs(),
                                   nn.BatchNorm2d(16), nn.ReLU())
        self.body = nn.Sequential(block(16, 16, pool=False), block(16, 32), block(32, 64),
                                  block(64, 128), block(128, 128))
        self.head = nn.Linear(128, 1)

    def features(self, x):
        x = F.conv2d(x, self.hpf, padding=2)
        return self.body(self.first(x))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3))).squeeze(1)


class ResBlock(nn.Module):
    def __init__(self, i, o, down=False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o))
        self.skip = nn.Identity() if i == o else nn.Sequential(
            nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o))
        self.pool = nn.AvgPool2d(3, stride=2, padding=1) if down else nn.Identity()

    def forward(self, x):
        return self.pool(F.relu(self.conv(x) + self.skip(x)))


class SRMResNet(nn.Module):
    """A2: fixed SRM bank as input channels + residual blocks.

    A2 changes several things at once compared with A1: 7 fixed filters, clipping at +-3,
    skip connections, and a wider and deeper body (2.4 M parameters against 0.25 M). A better
    score belongs to the whole package, not to one of them. Training recipe unchanged.
    """

    def __init__(self, width=32, truncate=3.0):
        super().__init__()
        bank = torch.from_numpy(srm_stack())
        self.register_buffer("hpf", bank.unsqueeze(1))  # (n, 1, 5, 5)
        self.truncate = truncate
        n = bank.shape[0]
        self.first = nn.Sequential(nn.Conv2d(n, width, 3, padding=1, bias=False), Abs(),
                                   nn.BatchNorm2d(width), nn.ReLU())
        self.body = nn.Sequential(
            ResBlock(width, width), ResBlock(width, width),          # no pooling
            ResBlock(width, 2 * width, down=True),
            ResBlock(2 * width, 4 * width, down=True),
            ResBlock(4 * width, 8 * width, down=True),
            ResBlock(8 * width, 8 * width, down=True))
        self.head = nn.Linear(8 * width, 1)

    def features(self, x):
        x = F.conv2d(x, self.hpf, padding=2)
        x = torch.clamp(x, -self.truncate, self.truncate)  # TLU, as in Ye et al. 2017
        return self.body(self.first(x))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3))).squeeze(1)


MODELS = {"A0": PlainCNN, "A1": StegoCNN, "A2": SRMResNet}


def build_model(name, **kw):
    return MODELS[name](**kw)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
