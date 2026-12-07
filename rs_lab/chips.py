"""切片与滑窗推理。大幅遥感影像不能整张塞进显存，这是工程上的第一道现实约束。"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np


def iter_chips(array, size, stride=None, pad=True):
    """在 (C,H,W) 影像上滑窗，产出 (y, x, chip)。"""
    stride = int(stride or size)
    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    _, height, width = arr.shape
    if pad:
        pad_y = (size - height % stride) % stride
        pad_x = (size - width % stride) % stride
        if pad_y or pad_x:
            arr = np.pad(arr, ((0, 0), (0, pad_y), (0, pad_x)), mode="reflect")
    _, height, width = arr.shape
    for y in range(0, max(height - size + 1, 1), stride):
        for x in range(0, max(width - size + 1, 1), stride):
            yield y, x, arr[:, y : y + size, x : x + size]


def extract_labeled_chips(image, mask, size, stride=None, min_foreground=0.0):
    """配对切片，返回 (X, Y)。X: (N,C,H,W)，Y: (N,H,W)。"""
    xs, ys = [], []
    for y, x, chip in iter_chips(image, size, stride):
        label = mask[y : y + size, x : x + size]
        if label.shape != (size, size):
            continue
        if min_foreground > 0 and (label > 0).mean() < min_foreground:
            continue
        xs.append(chip)
        ys.append(label)
    if not xs:
        raise ValueError("没有切出任何样本，检查 size/stride 与影像尺寸")
    return np.stack(xs), np.stack(ys)


def sliding_window_predict(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    image,
    size,
    overlap=0.25,
    aggregate="mean",
):
    """带重叠的滑窗推理 + 加权拼接，消除块边界的接缝。

    predict_fn 接收 (C, size, size)，返回 (size, size) 的得分图或标签图。
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    _, height, width = arr.shape
    stride = max(int(size * (1 - overlap)), 1)
    accum = np.zeros((height, width), dtype=np.float64)
    weight = np.zeros((height, width), dtype=np.float64)

    # 余弦窗：中间权重高、边缘权重低，专门压制块边界伪影
    ramp = 0.5 - 0.5 * np.cos(2 * np.pi * np.linspace(0, 1, size, endpoint=False))
    ramp = np.clip(ramp, 0.05, 1.0)
    kernel = np.outer(ramp, ramp)

    for y, x, chip in iter_chips(arr, size, stride, pad=False):
        pred = np.asarray(predict_fn(chip), dtype=np.float64)
        if pred.shape != (size, size):
            raise ValueError(f"predict_fn 应返回 ({size},{size})，收到 {pred.shape}")
        w = kernel if aggregate == "mean" else np.ones_like(kernel)
        h = min(size, height - y)
        v = min(size, width - x)
        accum[y : y + h, x : x + v] += pred[:h, :v] * w[:h, :v]
        weight[y : y + h, x : x + v] += w[:h, :v]

    return (accum / np.maximum(weight, 1e-6)).astype(np.float32)


def count_chips(array, size, stride=None):
    return sum(1 for _ in iter_chips(array, size, stride))
