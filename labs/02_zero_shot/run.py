"""阶段 02：零样本分割。

真模型（SamGeo）是升级关卡；没装 / 跑不动时自动走「光谱指数」教学替身。
两条路输出完全相同的格式，后面的 05/06/07 不用改一行代码 —— 这就是可插拔。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rs_lab import bands, load_config, metrics, raster, vector, viz  # noqa: E402


def spectral_zero_shot(image, order, aliases, scale):
    """教学替身：不训练、不用权重，只用三个归一化指数做规则分割。

    比值型指数对乘性光照变化不敏感，这是它能在两期影像间稳定工作的原因。
    """
    refl = bands.dn_to_reflectance(image, scale)
    ndwi = bands.ndwi(refl, order, aliases)
    ndbi = bands.ndbi(refl, order, aliases)
    ndvi = bands.index(refl, order, "NIR", "RED", aliases)
    pred = np.zeros(image.shape[1:], dtype=np.uint8)
    pred[ndwi > 0.35] = 2
    pred[(ndbi > 0.28) & (pred == 0)] = 1
    pred[(ndvi > 0.35) & (pred == 0)] = 3
    return pred, {"ndwi": ndwi, "ndbi": ndbi, "ndvi": ndvi}


def try_samgeo(image_path, cfg):
    """可选：真 SAM 路径。版本 API 有差异，异常时如实回退。"""
    if importlib.util.find_spec("samgeo") is None:
        return None, "未安装 segment-geospatial"
    try:
        from samgeo import SamGeo

        sam = SamGeo(model_type="vit_b")
        out = cfg.file("outputs", "02_sam_mask.tif")
        # 不同版本的 generate 签名略有差异，这里按常见的 (source, output) 调用
        sam.generate(str(image_path), output=str(out))
        arr, _ = raster.read_geotiff(out)
        return arr[0].astype(np.uint8), "SamGeo (vit_b) 自动掩码"
    except Exception as exc:  # noqa: BLE001
        return None, f"SamGeo 调用失败，已回退：{type(exc).__name__}: {exc}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam", action="store_true", help="尝试调用真实 SamGeo（需 GPU 与权重）")
    args = parser.parse_args()

    cfg = load_config()
    cfg.ensure_dirs()
    order = cfg.section("bands")["scene_order"]
    aliases = cfg.section("bands")["aliases"]
    scale = float(cfg.section("bands")["dn_scale"])
    tif = cfg.file("data", "demo_t1.tif")
    if not tif.exists():
        print("缺少示例影像，请先跑 labs/01_data/run.py")
        return 1

    image, profile = raster.read_geotiff(tif)
    gt, _ = raster.read_geotiff(cfg.file("data", "demo_mask_t1.tif"))
    gt = gt[0]

    print("=" * 66)
    print("阶段 02 | 零样本分割")
    print("=" * 66)

    route = "教学替身（光谱指数）"
    pred = None
    if args.sam:
        sam_pred, message = try_samgeo(tif, cfg)
        print(f"SamGeo 探测: {message}")
        if sam_pred is not None:
            pred, route = sam_pred, message
    if pred is None:
        pred, indices = spectral_zero_shot(image, order, aliases, scale)
        print("当前路径: 教学替身（NDWI/NDBI/NDVI 阈值）")
        print("  说明: 这不是 SAM，精度数字不能当作真实模型的水平。")
        print("  优势: 零标注、零权重、CPU 秒级、比值型指数抗光照变化。")
    else:
        print(f"当前路径: {route}")

    raster.write_geotiff(cfg.file("outputs", "02_pred.tif"), pred,
                         profile["transform"], profile["crs"])
    report = metrics.multiclass_report(pred, gt, 4, cfg.section("labels")["names"])
    print()
    print(metrics.format_report(report))

    # 模型输出 -> GIS 图层
    collection = vector.mask_to_geojson(
        pred, profile["transform"], profile["crs"],
        classes=(1, 2),
        class_names={1: "building", 2: "water"},
        min_area_px=12,
    )
    geo_path = vector.save_geojson(collection, cfg.file("outputs", "02_features.geojson"))
    print()
    print(f"矢量要素  : {vector.feature_stats(collection)}")
    print(f"GeoJSON   : {geo_path}")
    print("  注意: 坐标保持场景 CRS（EPSG:32649）。GeoJSON 规范默认 CRS84，")
    print("        导入 QGIS 时要手动指定 CRS，这正是矢量导出最常见的坑。")

    rgb = raster.to_uint8_rgb(image)
    viz.save_triptych(rgb, gt, pred, cfg.file("outputs", "02_triptych.png"),
                      title=f"零样本分割 | {route}")
    cfg.file("outputs", "02_scores.json").write_text(
        json.dumps({"route": route, "report": report}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print()
    print(f"三联图    : {cfg.file('outputs', '02_triptych.png')}")
    print("下一步    : labs/03_baseline/run.py  （看从零训练要付出什么代价）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
