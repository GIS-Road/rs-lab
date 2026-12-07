"""阶段 01：造一景带 CRS 的 6 波段影像，并亲手走一遍波段/CRS/切片。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rs_lab import bands, chips, load_config, raster, viz  # noqa: E402
from rs_lab.synth import build_scene, change_ground_truth  # noqa: E402


def main():
    cfg = load_config()
    cfg.ensure_dirs()
    scene = cfg.section("scene")
    order = cfg.section("bands")["scene_order"]
    transform = raster.transform_from_config(cfg)
    crs = scene["crs"]

    print("=" * 66)
    print("阶段 01 | 数据、波段、CRS")
    print("=" * 66)

    image_t1, mask_t1 = build_scene(cfg, "t1")
    image_t2, mask_t2 = build_scene(cfg, "t2")
    change_gt = change_ground_truth(mask_t1, mask_t2)

    files = {
        "demo_t1.tif": image_t1,
        "demo_t2.tif": image_t2,
        "demo_mask_t1.tif": mask_t1,
        "demo_mask_t2.tif": mask_t2,
        "change_gt.tif": change_gt,
    }
    for name, array in files.items():
        raster.write_geotiff(cfg.file("data", name), array, transform, crs)
    print(f"已写出 {len(files)} 个 GeoTIFF 到 {cfg.dir('data')}")

    # 读回来，确认 CRS / transform / dtype 没有被悄悄改掉
    array, profile = raster.read_geotiff(cfg.file("data", "demo_t1.tif"))
    print()
    print(raster.describe(profile))

    # 波段对齐诊断：这是接真模型前最该先看的一眼
    print()
    print(bands.diagnose(order, cfg.section("bands")["prithvi_order"],
                         cfg.section("bands")["aliases"]))
    aligned, used = bands.align_bands(
        array, order, cfg.section("bands")["prithvi_order"], cfg.section("bands")["aliases"]
    )
    print(f"对齐后 shape={aligned.shape}，顺序={used}")

    # DN -> 反射率 -> 指数
    scale = float(cfg.section("bands")["dn_scale"])
    refl = bands.dn_to_reflectance(array, scale)
    ndwi = bands.ndwi(refl, order)
    ndbi = bands.ndbi(refl, order)
    print()
    print(f"DN 范围          : {array.min()} ~ {array.max()}")
    print(f"反射率范围       : {refl.min():.3f} ~ {refl.max():.3f}")
    print(f"NDWI 范围        : {ndwi.min():.3f} ~ {ndwi.max():.3f}  (水体为正)")
    print(f"NDBI 范围        : {ndbi.min():.3f} ~ {ndbi.max():.3f}  (建筑偏正)")
    for label, values in [("背景", mask_t1 == 0), ("建筑", mask_t1 == 1),
                          ("水体", mask_t1 == 2), ("植被", mask_t1 == 3)]:
        print(f"  {label} NDWI={ndwi[values].mean():+.3f}  NDBI={ndbi[values].mean():+.3f}")

    # 切片：大幅影像不能整张进显存
    size = int(cfg.section("model")["chip_size"])
    stride = int(cfg.section("model")["stride"])
    count = chips.count_chips(array, size, stride)
    print()
    print(f"切片 size={size} stride={stride} -> {count} 块（stride<size 会产生重叠）")

    # 出图
    rgb = raster.to_uint8_rgb(array)
    base_png = cfg.file("data", "demo_rgb.png")
    raster.save_png(rgb, base_png)
    viz.save_triptych(rgb, mask_t1, change_gt,
                      cfg.file("outputs", "01_overview.png"),
                      title="T1 影像 / 地物真值 / T2 新增建筑（变化真值）")

    summary = [
        "阶段 01 小结",
        "=" * 50,
        f"影像      : {array.shape[0]} 波段, {array.shape[2]}x{array.shape[1]} px",
        f"CRS       : {crs}",
        f"transform : {transform}",
        f"切片数    : {count}",
        f"变化真值  : {int(change_gt.sum())} px（T2 新增建筑）",
        "",
        "关键理解：",
        "1) GeoTIFF 比 PNG 多了 CRS + transform，像素才有地理位置。",
        "2) 波段顺序是约定，不是数据自带属性；换传感器必须显式对齐。",
        "3) 同一地物在不同光照下 DN 会变 -> 这就是变化检测的伪变化来源。",
        "4) 指数（NDWI/NDBI）是最朴素的「零样本模型」，02 会用它当教学替身。",
    ]
    cfg.file("outputs", "01_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print()
    print(f"预览图      : {cfg.file('outputs', '01_overview.png')}")
    print(f"RGB 底图    : {base_png}")
    print("下一步      : labs/02_zero_shot/run.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
