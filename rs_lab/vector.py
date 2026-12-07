"""栅格掩膜 -> 矢量要素。模型输出只有变成 GIS 图层，才算交付。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rasterio.features import shapes
from shapely.geometry import mapping, shape


def mask_to_features(mask, transform, class_value=1, min_area_px=0, properties=None):
    """把某一类的掩膜转成 GeoJSON Feature 列表。

    shapes() 会按 transform 把像素坐标换成投影坐标，所以面积单位随 CRS。
    """
    arr = np.asarray(mask)
    binary = (arr == int(class_value)).astype(np.uint8)
    if not binary.any():
        return []
    res_x = abs(transform.a) if hasattr(transform, "a") else 1.0
    res_y = abs(transform.e) if hasattr(transform, "e") else 1.0
    min_area = float(min_area_px) * res_x * res_y
    base = dict(properties or {})
    features = []
    for geom, value in shapes(binary, mask=binary > 0, transform=transform):
        if value != 1:
            continue
        poly = shape(geom)
        if poly.is_empty or poly.area < min_area:
            continue
        props = {
            "class": int(class_value),
            "area_m2": round(float(poly.area), 2),
            **base,
        }
        features.append({"type": "Feature", "properties": props, "geometry": mapping(poly)})
    return features


def mask_to_geojson(mask, transform, crs, classes=(1,), class_names=None, min_area_px=0):
    """多类别一次性转。注意：GeoJSON 规范默认 CRS84，本项目保留投影坐标，
    并在 collection 上写 crs 字段提示；导入 QGIS 时需手动指定该 CRS。
    """
    names = dict(class_names or {})
    features = []
    for value in classes:
        feats = mask_to_features(
            mask, transform, value, min_area_px,
            properties={"class_name": names.get(int(value), f"class_{value}")},
        )
        features.extend(feats)
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": str(crs)}},
        "features": features,
    }


def save_geojson(collection, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(collection, handle, ensure_ascii=False, indent=2)
    return path


def load_geojson(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def feature_stats(collection):
    """按类别统计个数与面积，用于快速判断结果是否离谱。"""
    stats = {}
    for feat in collection.get("features", []):
        props = feat.get("properties", {})
        key = str(props.get("class_name", props.get("class", "unknown")))
        entry = stats.setdefault(key, {"count": 0, "area_m2": 0.0})
        entry["count"] += 1
        entry["area_m2"] += float(props.get("area_m2", 0))
    for entry in stats.values():
        entry["area_m2"] = round(entry["area_m2"], 2)
    return stats


def to_geopackage(collection, path, crs, layer="result"):
    """可选升级：装了 geopandas/fiona 才能用。失败不阻断主流程。"""
    try:
        import geopandas as gpd
        from shapely.geometry import shape as make_shape
    except ImportError:
        return None, "未安装 geopandas，已跳过 GPKG（GeoJSON 仍可用）"
    features = collection.get("features", [])
    if not features:
        return None, "无要素，跳过 GPKG"
    geoms = [make_shape(f["geometry"]) for f in features]
    props = [f.get("properties", {}) for f in features]
    gdf = gpd.GeoDataFrame(props, geometry=geoms, crs=crs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, layer=layer, driver="GPKG")
    return path, "ok"


def to_pixel_coords(collection, transform):
    """给前端预览用：把投影坐标换算回像素坐标，方便直接画在 PNG 上。"""
    inv = ~transform
    out = []
    for feat in collection.get("features", []):
        geom = feat["geometry"]
        rings = geom["coordinates"] if geom["type"] == "Polygon" else \
            [r for poly in geom["coordinates"] for r in poly]
        pixels = []
        for ring in rings:
            px = []
            for x, y in ring:
                col, row = inv * (x, y)
                px.append([round(float(col), 2), round(float(row), 2)])
            pixels.append(px)
        out.append({
            "type": "Feature",
            "properties": feat.get("properties", {}),
            "geometry": {"type": "Polygon", "coordinates": [pixels[0]]} if pixels else geom,
        })
    return out
