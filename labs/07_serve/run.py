"""阶段 07：从「模型输出」到「可交付成果」。

做三件事：GeoJSON/GPKG 矢量导出、生成前端可直接打开的静态数据、
给出 REST 服务示例骨架。对应 Raster Vision 的 bundle 环节。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rs_lab import load_config, raster, vector  # noqa: E402

API_EXAMPLE = '''"""FastAPI 推理服务骨架（需 uv pip install --python .venv fastapi uvicorn）。

真实项目里把 load_model() 换成 SamGeo / TerraTorch 加载逻辑即可，
输入 GeoTIFF -> 输出 GeoJSON，接口契约不用改。
"""
from fastapi import FastAPI, UploadFile
from rs_lab import raster, vector, bands

app = FastAPI(title="geoai-lab inference")

@app.post("/segment")
async def segment(file: UploadFile, prompt: str = "building"):
    # 1. 保存上传影像并读出 CRS / transform
    # 2. 调用模型得到掩膜（此处省略）
    # 3. mask_to_geojson -> 保留投影信息
    return {"status": "replace load_model() with your SamGeo / Prithvi pipeline"}
'''


def load_or_empty(path, cfg):
    if not Path(path).exists():
        print(f"  缺少 {path.name}，跳过该图层（先跑 02/05 可补齐）")
        return {"type": "FeatureCollection", "features": []}
    return vector.load_geojson(path)


def main():
    cfg = load_config()
    cfg.ensure_dirs()
    print("=" * 66)
    print("阶段 07 | 导出与服务")
    print("=" * 66)

    _, profile = raster.read_geotiff(cfg.file("data", "demo_t1.tif"))
    transform = profile["transform"]
    crs = str(profile["crs"])

    features = load_or_empty(cfg.file("outputs", "02_features.geojson"), cfg)
    changes = load_or_empty(cfg.file("outputs", "05_changes.geojson"), cfg)

    # 可选升级：GeoPackage（QGIS / ArcGIS 直接打开）
    gpkg, message = vector.to_geopackage(features, cfg.file("outputs", "07_features.gpkg"), crs)
    print(f"GeoPackage: {message if gpkg is None else gpkg}")

    # 前端底图
    src_png = cfg.file("data", "demo_rgb.png")
    dst_png = cfg.dir("web") / "preview_base.png"
    if src_png.exists():
        shutil.copyfile(src_png, dst_png)
    else:
        image, _ = raster.read_geotiff(cfg.file("data", "demo_t1.tif"))
        raster.save_png(raster.to_uint8_rgb(image), dst_png)

    # 静态数据：用 .js 而不是 .json，保证 file:// 双击打开也能读到
    metrics_payload = {}
    p06 = cfg.file("outputs", "06_report.json")
    if p06.exists():
        metrics_payload = json.loads(p06.read_text(encoding="utf-8")).get("best", {})

    result = {
        "title": "geoai-lab | AI 遥感全链路演示",
        "subtitle": "合成示例影像 · 地物提取 + 变化检测",
        "width": int(profile["width"]),
        "height": int(profile["height"]),
        "crs": crs,
        "image": "preview_base.png",
        "layers": [
            {"name": "地物提取（建筑/水体）", "color": "#185FA5",
             "features": vector.to_pixel_coords(features, transform)},
            {"name": "T2 新增建筑", "color": "#C0392B",
             "features": vector.to_pixel_coords(changes, transform)},
        ],
        "stats": {
            "地物要素": vector.feature_stats(features),
            "变化图斑": vector.feature_stats(changes),
        },
        "metrics": metrics_payload,
    }
    js_path = cfg.dir("web") / "result.js"
    js_path.write_text(
        "window.LAB_RESULT = " + json.dumps(result, ensure_ascii=False, indent=2) + ";\n",
        encoding="utf-8",
    )
    cfg.file("outputs", "07_api_example.py").write_text(API_EXAMPLE, encoding="utf-8")
    print(f"前端数据  : {js_path}")
    print(f"底图      : {dst_png}")
    print(f"API 骨架  : {cfg.file('outputs', '07_api_example.py')}")
    print()
    print("交付清单: GeoJSON（通用）/ GPKG（桌面 GIS）/ 静态预览（浏览器）/ REST 骨架（系统集成）")
    print("下一步  : labs/08_capstone/run.py 或双击 web/index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
