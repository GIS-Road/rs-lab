"""GeoTIFF 读写、CRS 与仿射变换。遥感与普通 CV 的第一道分水岭就在这里。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._env import ensure_proj_env

ensure_proj_env()

try:
    import rasterio
    from rasterio.transform import from_origin
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "缺少 rasterio。请在项目虚拟环境中执行: "
        "uv pip install --python .venv rasterio"
    ) from exc


def transform_from_config(cfg):
    """像素坐标 -> 投影坐标。from_origin 的参数是左上角 + 像元大小。"""
    s = cfg.section("scene")
    return from_origin(
        float(s["origin_x"]),
        float(s["origin_y"]),
        float(s["resolution_m"]),
        float(s["resolution_m"]),
    )


def write_geotiff(path, array, transform, crs, dtype=None, nodata=None):
    """array 支持 (H, W) 或 (C, H, W)。"""
    arr = np.asarray(array)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 3:
        raise ValueError(f"只支持 2D/3D 数组，收到 shape={arr.shape}")
    if dtype is None:
        dtype = arr.dtype
    arr = arr.astype(dtype, copy=False)
    profile = {
        "driver": "GTiff",
        "height": arr.shape[1],
        "width": arr.shape[2],
        "count": arr.shape[0],
        "dtype": arr.dtype.name,
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        for idx, desc in enumerate(_band_names(arr.shape[0]), start=1):
            dst.set_band_description(idx, desc)
    return path


def _band_names(count):
    defaults = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
    return defaults[:count] if count <= len(defaults) else [f"B{i}" for i in range(1, count + 1)]


def read_geotiff(path):
    """返回 (array, profile)。array 形状统一为 (C, H, W)。"""
    with rasterio.open(path) as src:
        array = src.read()
        profile = src.profile.copy()
        profile["band_descriptions"] = list(src.descriptions)
    return array, profile


def read_band_names(profile):
    names = [n for n in profile.get("band_descriptions", []) if n]
    return names or _band_names(profile.get("count", 1))


def to_uint8_rgb(array, rgb_idx=(2, 1, 0), lo=2, hi=98):
    """多波段 -> 8bit RGB。用百分位拉伸，别用 min/max（一个异常像元就毁了整张图）。"""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    channels = []
    for idx in rgb_idx:
        band = arr[idx]
        p_lo, p_hi = np.percentile(band, [lo, hi])
        scaled = np.clip((band - p_lo) / max(p_hi - p_lo, 1e-6), 0, 1)
        channels.append((scaled * 255).astype(np.uint8))
    return np.stack(channels, axis=-1)


def save_png(rgb, path):
    """RGB uint8 数组 -> PNG。"""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path)
    return path


def apply_affine(transform, col, row):
    """像素 (col, row) -> 投影 (x, y)。写 GeoJSON 时会用到。"""
    return transform * (col, row)


def describe(profile):
    lines = [
        f"尺寸        : {profile['width']} x {profile['height']} px, {profile['count']} 波段",
        f"dtype       : {profile['dtype']}",
        f"CRS         : {profile.get('crs')}",
        f"transform   : {profile.get('transform')}",
        f"波段名      : {read_band_names(profile)}",
    ]
    return "\n".join(lines)
