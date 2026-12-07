"""极简网络与训练循环。手写而不是调库，是为了让你看见每一步在干什么。

依赖 torch，惰性使用：不跑 03/04 时不会 import。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TinyUNet(nn.Module):
    """输入 (B,C,H,W) -> logits (B,n_classes,H,W)。带两次下采样和跳跃连接。"""

    def __init__(self, in_ch=6, n_classes=4, base=16):
        super().__init__()
        self.base = base
        self.enc1 = ConvBNReLU(in_ch, base)
        self.enc2 = ConvBNReLU(base, base * 2)
        self.bottleneck = ConvBNReLU(base * 2, base * 2)
        self.dec1 = ConvBNReLU(base * 4, base)
        self.dec2 = ConvBNReLU(base * 2, base)
        self.head = nn.Conv2d(base, n_classes, 1)

    def forward_features(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(F.max_pool2d(s1, 2))
        return self.bottleneck(F.max_pool2d(s2, 2)), (s1, s2)

    def forward(self, x):
        feat, (s1, s2) = self.forward_features(x)
        up1 = F.interpolate(feat, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([up1, s2], dim=1))
        up2 = F.interpolate(d1, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([up2, s1], dim=1))
        return self.head(d2)


class ReconstructionHead(nn.Module):
    """自监督代理头：从影像预测「物理先验目标」（本项目用 NDWI/NDBI/NDVI）。

    这些指数可以直接从影像算出，不需要任何人工标注，但要求编码器真正学会
    区分水体/建筑/植被 —— 比单纯去噪重建更接近基础模型的预训练思想。
    """

    def __init__(self, feat_ch, out_ch):
        super().__init__()
        self.head = nn.Conv2d(feat_ch, out_ch, 1)

    def forward(self, feat, size):
        return F.interpolate(self.head(feat), size=size, mode="bilinear", align_corners=False)


class LinearProbe(nn.Module):
    """冻结编码器 + 1x1 线性头。这就是「冻结特征 + 轻量头」的最小完整实现。"""

    def __init__(self, encoder, feat_ch, n_classes, freeze=True):
        super().__init__()
        self.encoder = encoder
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad_(False)
        self.head = nn.Conv2d(feat_ch, n_classes, 1)

    def train(self, mode=True):
        # 冻结的编码器必须保持 eval：否则 BatchNorm 仍会更新 running stats，
        # 「冻结」就名不副实了。这是迁移学习里很容易忽略的细节。
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        feat, _ = self.encoder.forward_features(x)
        return F.interpolate(self.head(feat), size=x.shape[-2:], mode="bilinear", align_corners=False)


def class_weights(labels, n_classes):
    """按频率倒数给类别加权，缓解「全是背景」导致的偷懒解。"""
    counts = np.bincount(labels.ravel(), minlength=n_classes).astype(np.float32)
    weights = 1.0 / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def train_segmentation(model, X, Y, steps, lr, n_classes, device="cpu", seed=0):
    """固定步数的小样本训练。返回 loss 列表。"""
    rng = np.random.default_rng(seed)
    weight = class_weights(Y, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=float(lr)
    )
    model.train()
    losses = []
    batch = min(8, len(X))
    for step in range(int(steps)):
        idx = rng.integers(0, len(X), size=batch)
        xb = torch.from_numpy(X[idx]).float().to(device) / 10000.0
        yb = torch.from_numpy(Y[idx]).long().to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def pretrain_encoder(encoder, image, steps, targets, device="cpu", seed=0, noise=0.04):
    """自监督预训练：预测物理指数图。零人工标注，但学到的特征带地物语义。

    targets: (K, H, W)，与 image 空间对齐，值域建议 [0, 1]。
    """
    rng = np.random.default_rng(seed)
    n_targets = targets.shape[0]
    head = ReconstructionHead(encoder.base * 2, n_targets).to(device)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=1e-3
    )
    full = torch.from_numpy(image).float().to(device).unsqueeze(0) / 10000.0
    target = torch.from_numpy(np.asarray(targets, dtype=np.float32)).to(device).unsqueeze(0)
    encoder.train()
    losses = []
    crop = min(256, full.shape[-1], full.shape[-2])
    for _ in range(int(steps)):
        # 随机裁块训练，比整景快得多，也更接近真实预训练做法
        y = int(rng.integers(0, full.shape[-2] - crop + 1))
        x = int(rng.integers(0, full.shape[-1] - crop + 1))
        patch = full[..., y : y + crop, x : x + crop]
        label = target[..., y : y + crop, x : x + crop]
        noisy = patch + torch.randn_like(patch) * noise
        optimizer.zero_grad()
        feat, _ = encoder.forward_features(noisy)
        pred = head(feat, patch.shape[-2:])
        loss = F.mse_loss(pred, label)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


@torch.no_grad()
def predict_labels(model, image, device="cpu", tile=256):
    """整景预测。影像大时按 tile 切块，避免一次吃掉太多内存。"""
    model.eval()
    _, height, width = image.shape
    out = np.zeros((height, width), dtype=np.uint8)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            chip = image[:, y : min(y + tile, height), x : min(x + tile, width)]
            tensor = torch.from_numpy(chip).float().unsqueeze(0).to(device) / 10000.0
            logits = model(tensor)
            pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            out[y : y + pred.shape[0], x : x + pred.shape[1]] = pred
    return out


def save_weights(model, path):
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path
