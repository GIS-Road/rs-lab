"""一键自检：依赖、配置、核心函数、01 阶段产物。不跑训练，几秒内结束。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PASS, FAIL = "OK  ", "FAIL"


def check(label, fn):
    try:
        detail = fn()
        print(f"[{PASS}] {label}" + (f"  {detail}" if detail else ""))
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[{FAIL}] {label}  {type(exc).__name__}: {exc}")
        return False


def main():
    print("=" * 66)
    print("geoai-lab 一键自检")
    print("=" * 66)
    results = []

    results.append(check("核心库导入", lambda: __import__("rs_lab") and "rs_lab"))

    def cfg_check():
        from rs_lab import load_config
        cfg = load_config()
        cfg.ensure_dirs()
        return f"seed={cfg['seed']}, root={cfg.root.name}"

    results.append(check("配置加载与目录", cfg_check))

    def numpy_check():
        import numpy as np
        from rs_lab import bands, chips, metrics
        arr = np.arange(6 * 32 * 32, dtype=np.float32).reshape(6, 32, 32)
        aligned, _ = bands.align_bands(arr, ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"])
        assert aligned.shape == (6, 32, 32)
        assert chips.count_chips(arr, 16, 16) == 4
        assert metrics.binary_scores(np.ones((4, 4)), np.ones((4, 4)))["iou"] == 1.0
        return "align_bands / chips / metrics"

    results.append(check("核心函数（纯 numpy）", numpy_check))

    def raster_check():
        from rs_lab import load_config, raster
        cfg = load_config()
        import numpy as np
        arr = np.zeros((2, 16, 16), dtype=np.uint16)
        t = raster.transform_from_config(cfg)
        path = cfg.file("outputs", "_verify.tif")
        raster.write_geotiff(path, arr, t, cfg.section("scene")["crs"])
        back, profile = raster.read_geotiff(path)
        assert back.shape == arr.shape and profile["crs"] == cfg.section("scene")["crs"]
        path.unlink(missing_ok=True)
        return "GeoTIFF 写读 + CRS 保持"

    results.append(check("栅格 IO", raster_check))

    def stage01():
        script = ROOT / "labs" / "01_data" / "run.py"
        proc = subprocess.run([sys.executable, str(script)], cwd=str(ROOT),
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or "")[-600:])
        return "生成 T1/T2/真值/变化真值"

    results.append(check("阶段 01 端到端", stage01))

    def artifacts():
        from rs_lab import load_config
        cfg = load_config()
        required = ["demo_t1.tif", "demo_t2.tif", "demo_mask_t1.tif",
                    "demo_mask_t2.tif", "change_gt.tif", "demo_rgb.png"]
        missing = [n for n in required if not cfg.file("data", n).exists()]
        if missing:
            raise FileNotFoundError(missing)
        return f"{len(required)} 个文件齐全"

    results.append(check("产物完整性", artifacts))

    print("-" * 66)
    ok = sum(results)
    print(f"通过 {ok}/{len(results)}")
    if ok == len(results):
        print("下一步: labs/08_capstone/run.py  （或直接双击 web/index.html）")
    else:
        print("按上面 FAIL 项排查，或看 docs/TROUBLESHOOTING.md")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
