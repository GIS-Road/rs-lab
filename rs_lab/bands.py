"""波段对齐、DN→反射率、归一化。

这是把「真模型」接进来的最大坑：Prithvi-EO-2.0 在 HLS 六波段固定序上预训练，
拿 Sentinel-2 直接喂进去，波段错位 + 未做归一化，效果会差到像是模型不行。
本模块把这件事变成可检查、可复现的步骤。
"""
from __future__ import annotations

import numpy as np

HLS_ORDER = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
HLS_MEAN = np.array([0.0746, 0.0777, 0.0768, 0.2661, 0.1727, 0.1034], dtype=np.float32)
HLS_STD = np.array([0.0450, 0.0475, 0.0486, 0.1170, 0.0826, 0.0681], dtype=np.float32)

DEFAULT_ALIASES = {
    "NIR_NARROW": "NIR", "NIR_N": "NIR", "B08": "NIR", "B8": "NIR", "NIR1": "NIR",
    "SWIR_1": "SWIR1", "SWIR_2": "SWIR2", "B11": "SWIR1", "B12": "SWIR2",
    "B02": "BLUE", "B03": "GREEN", "B04": "RED",
}


def canonical(name, aliases=None):
    """把各种命名习惯统一到标准名。"""
    table = {k.upper(): v.upper() for k, v in (aliases or DEFAULT_ALIASES).items()}
    key = str(name).upper()
    while key in table and table[key] != key:
        key = table[key]
    return key


def align_bands(array, source_order, target_order=None, aliases=None):
    """按目标顺序重排波段，返回 (重排后的数组, 实际使用的顺序)。

    array: (C, H, W) 或 (H, W, C) —— 由调用方通过 array_is_hw c 参数指定。
    """
    target = [canonical(b, aliases) for b in (target_order or HLS_ORDER)]
    source = [canonical(b, aliases) for b in source_order]
    arr = np.asarray(array)
    if arr.ndim != 3 or arr.shape[0] not in (len(source),):
        raise ValueError(
            f"array 应为 (C,H,W) 且 C={len(source)}，收到 {arr.shape}。"
            "若你的数组是 (H,W,C)，请先 np.transpose(2,0,1)。"
        )
    lookup = {name: idx for idx, name in enumerate(source)}
    missing = [name for name in target if name not in lookup]
    if missing:
        raise KeyError(f"源影像缺少目标波段 {missing}；现有 {source}")
    indices = [lookup[name] for name in target]
    return arr[indices].copy(), target


def dn_to_reflectance(array, scale=0.0001, clip=True):
    """整型 DN -> [0,1] 反射率。Sentinel-2 L2A / HLS 常用 1e-4。"""
    arr = np.asarray(array, dtype=np.float32) * float(scale)
    return np.clip(arr, 0, 1) if clip else arr


def normalize(array, mean=HLS_MEAN, std=HLS_STD):
    """逐波段标准化。mean/std 形状须为 (C,) 或 (C,1,1)。"""
    arr = np.asarray(array, dtype=np.float32)
    m = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
    return (arr - m) / np.maximum(s, 1e-6)


def percentile_norm(array, lo=2, hi=98, per_band=True):
    """用自己的影像统计做拉伸。高纬度/特殊季节下比全局统计更稳。"""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    out = np.empty_like(arr)
    for idx, band in enumerate(arr):
        p_lo, p_hi = np.percentile(band, [lo, hi]) if per_band else (lo, hi)
        out[idx] = np.clip((band - p_lo) / max(p_hi - p_lo, 1e-6), 0, 1)
    return out


def index(array, order, numerator, denominator, aliases=None):
    """归一化指数，例如 NDWI/NDBI。返回 [-1, 1] 浮点图。"""
    names = [canonical(b, aliases) for b in order]
    a = canonical(numerator, aliases)
    b = canonical(denominator, aliases)
    if a not in names or b not in names:
        raise KeyError(f"计算指数需要 {a}/{b}，现有 {names}")
    x = array[names.index(a)].astype(np.float32)
    y = array[names.index(b)].astype(np.float32)
    return (x - y) / np.maximum(x + y, 1e-6)


def ndwi(array, order, aliases=None):
    """(GREEN - NIR) / (GREEN + NIR)，水体为正。"""
    return index(array, order, "GREEN", "NIR", aliases)


def ndbi(array, order, aliases=None):
    """(SWIR1 - NIR) / (SWIR1 + NIR)，建筑/裸地偏正。"""
    return index(array, order, "SWIR1", "NIR", aliases)


def diagnose(source_order, target_order=None, aliases=None):
    """打印对齐诊断。教学用：先看报告，再决定是否重排。"""
    target = [canonical(b, aliases) for b in (target_order or HLS_ORDER)]
    source = [canonical(b, aliases) for b in source_order]
    lines = [
        "波段对齐诊断",
        f"  源顺序   : {list(source_order)} -> {source}",
        f"  目标顺序 : {list(target_order or HLS_ORDER)} -> {target}",
        f"  是否需要重排 : {'是' if source != target else '否（顺序已一致）'}",
        f"  缺失波段 : {[b for b in target if b not in source] or '无'}",
        "  提醒     : 顺序对了还不够，DN->反射率 + 归一化统计必须一起对齐",
    ]
    return "\n".join(lines)
