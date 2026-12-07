"""geoai-lab 核心库。

轻量模块直接导入；依赖 rasterio / matplotlib 的模块惰性加载，
这样 labs/00_env 在缺依赖的机器上也能跑环境体检。
"""
from __future__ import annotations

import importlib

from ._env import ensure_proj_env, proj_status

# 必须在 import rasterio 之前修正 PROJ/GDAL 数据目录（Windows + QGIS 环境）
ensure_proj_env()

from .config import ROOT, Config, load_config
from . import bands, chips, metrics

_LAZY = {"raster", "vector", "viz", "catalog", "nets", "synth"}

__all__ = [
    "ROOT", "Config", "load_config", "proj_status",
    "bands", "chips", "metrics", "raster", "vector", "viz", "catalog",
    "nets", "synth",
]


def __getattr__(name):
    if name in _LAZY:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
