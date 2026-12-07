"""阶段 00：环境体检。零依赖，任何机器上都能先跑这个。"""
from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CORE = ["numpy", "yaml", "PIL", "rasterio", "shapely", "matplotlib"]
TRAIN = ["torch"]
UPGRADE = ["segment_geospatial", "samgeo", "torchgeo", "terratorch", "geopandas", "fastapi"]


def status(name):
    return "OK" if importlib.util.find_spec(name) else "MISSING"


def main():
    print("=" * 66)
    print("geoai-lab 环境体检")
    print("=" * 66)
    print(f"Python      : {platform.python_version()}  ({sys.executable})")
    print(f"平台        : {platform.system()} {platform.machine()}")
    print(f"项目根      : {ROOT}")
    print()
    print("第 1 层 核心（必须）")
    for name in CORE:
        print(f"  {name:<26} {status(name)}")
    print("第 1 层 训练（03/04 需要）")
    for name in TRAIN:
        print(f"  {name:<26} {status(name)}")
    print("第 2/3 层 升级关卡（装不上就自动降级，不阻断）")
    for name in UPGRADE:
        print(f"  {name:<26} {status(name)}")

    # Windows 上装过 QGIS 时最常见的隐性坑
    try:
        from rs_lab import proj_status

        print(f"\nPROJ 数据   : {proj_status()}")
        print("  （项目已自动把 PROJ_LIB/GDAL_DATA 指向 rasterio 自带数据，不影响 QGIS）")
    except Exception as exc:  # noqa: BLE001
        print(f"\nPROJ 检查   : 跳过（{type(exc).__name__}）")

    print()
    try:
        import torch
        print(f"torch       : {torch.__version__}")
        print(f"CUDA 可用   : {torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            print("  -> 当前是 CPU 版 torch。本项目所有实验按 CPU 设计，能跑完。")
            print("  -> 想吃 RTX 2060 6GB：另装 CUDA 版 torch，并把 batch 调小（6GB 偏紧）。")
    except ImportError:
        print("torch       : 未安装 -> 跳过 03/04 的训练部分，其余阶段不受影响")

    missing = [n for n in CORE if status(n) == "MISSING"]
    print()
    if missing:
        print(f"缺少核心依赖 {missing}，执行：")
        print("  uv venv --python 3.13 --system-site-packages .venv")
        print("  uv pip install --python .venv rasterio shapely matplotlib pyyaml pillow")
        print("然后: scripts/verify.py")
        return 1
    print("核心依赖齐全。下一步: labs/01_data/run.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
