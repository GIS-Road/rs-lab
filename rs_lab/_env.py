"""修复 Windows 上 QGIS 与 rasterio 的 PROJ 数据库冲突。

典型报错：
  CRSError: ... QGIS 3.40.0\\share\\proj\\proj.db contains
  DATABASE.LAYOUT.VERSION.MINOR = 4 whereas a number >= 6 is expected

原因：机器装过 QGIS，系统环境变量 PROJ_LIB / GDAL_DATA 指向 QGIS 自带的
旧版 PROJ 数据；而 pip/uv 装的 rasterio wheel 自带新版 PROJ，两个版本不兼容。

做法：在 import rasterio 之前，把 PROJ_LIB / PROJ_DATA / GDAL_DATA
改指到 rasterio wheel 自带的目录。只改当前 Python 进程，不影响 QGIS。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_FIXED = False
_ACTIVE = None


def find_rasterio_data():
    """不 import rasterio 就定位它自带的数据目录（避免提前初始化 GDAL）。"""
    for entry in sys.path:
        base = Path(entry)
        proj_db = base / "rasterio" / "proj_data" / "proj.db"
        if proj_db.is_file():
            return proj_db.parent, proj_db.parent.parent / "gdal_data"
    try:
        import rasterio

        base = Path(rasterio.__file__).parent
        proj_db = base / "proj_data" / "proj.db"
        if proj_db.is_file():
            return proj_db.parent, base / "gdal_data"
    except Exception:  # noqa: BLE001
        pass
    return None, None


def ensure_proj_env():
    """幂等。返回生效的 proj 数据目录，找不到则返回 None。"""
    global _FIXED, _ACTIVE
    if _FIXED:
        return _ACTIVE
    _FIXED = True
    proj_dir, gdal_dir = find_rasterio_data()
    if proj_dir is None:
        return None
    os.environ["PROJ_LIB"] = str(proj_dir)
    os.environ["PROJ_DATA"] = str(proj_dir)
    if gdal_dir.is_dir():
        os.environ["GDAL_DATA"] = str(gdal_dir)
    else:
        os.environ.pop("GDAL_DATA", None)
    _ACTIVE = str(proj_dir)
    return _ACTIVE


def proj_status():
    """给 00_env 用：报告当前是否还有冲突风险。"""
    proj_dir, _ = find_rasterio_data()
    current = os.environ.get("PROJ_LIB") or os.environ.get("PROJ_DATA") or ""
    if not current:
        return "未设置 PROJ_LIB（通常没问题）"
    if proj_dir and Path(current).resolve() == proj_dir.resolve():
        return "已指向 rasterio 自带 PROJ 数据（安全）"
    return f"指向 {current}（若来自 QGIS，可能版本冲突）"
