"""The network that says which pixel belongs to which body part, given the picture and the skeleton."""
from __future__ import annotations

import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CLASSES = 13  # background + the 12 parts of Code/synth3d/character.py


def _double(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class PartNet(nn.Module):
    """U-Net on a ResNet-34. Input: picture and skeleton picture, 6 channels, 0..1; sides divisible by 32."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        from torchvision.models import resnet34
        r = resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        first = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            first.weight[:, :3] = r.conv1.weight
            first.weight[:, 3:] = 0.3 * r.conv1.weight
        self.stem = nn.Sequential(first, r.bn1, r.relu)
        self.down = nn.ModuleList([nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        self.up = nn.ModuleList([_double(512 + 256, 256), _double(256 + 128, 128), _double(128 + 64, 64), _double(64 + 64, 48)])
        self.last = nn.Sequential(_double(48 + 6, 32), nn.Conv2d(32, CLASSES, 1))
        self.light = False  # training: compute the large pictures of the last stages twice instead of keeping them (a third less memory)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406] * 2).view(1, 6, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225] * 2).view(1, 6, 1, 1), persistent=False)

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint
        run = (lambda part, v: checkpoint(part, v, use_reentrant=False)) if self.light and self.training else (lambda part, v: part(v))
        x = (x - self.mean) / self.std
        skips = [self.stem(x)]
        for d in self.down:
            skips.append(d(skips[-1]))
        y = skips.pop()
        for u in self.up:
            s = skips.pop()
            y = run(u, torch.cat([F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return run(self.last, torch.cat([y, x], 1))


def load(path, device="cuda") -> PartNet:
    net = PartNet()
    net.load_state_dict(torch.load(pathlib.Path(path), map_location="cpu")["net"])
    return net.to(device).eval()


@torch.no_grad()
def predict(net: PartNet, rgb: np.ndarray, skeleton: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """rgb, skeleton: (H, W, 3) uint8; mask: bool. Every pixel of the mask gets one of the 12 parts."""
    H, W = mask.shape
    dev = next(net.parameters()).device
    x = torch.from_numpy(np.concatenate([rgb, skeleton], 2).copy()).permute(2, 0, 1)[None].float().to(dev) / 255
    pad = (0, -W % 32, 0, -H % 32)
    y = net(F.pad(x, pad, mode="replicate"))[0, :, :H, :W].float()
    y[0] = -1e4
    return np.where(mask, y.argmax(0).cpu().numpy(), 0).astype(np.uint8)
