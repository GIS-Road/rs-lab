"""上游项目与公开数据产品索引。

用途：本项目自己实现了一遍精简内核后，再去读这些仓库的源码，
才知道「工业级实现」多做了哪些事。docs/UPSTREAM.md 给了阅读顺序。
"""
from __future__ import annotations

UPSTREAM = [
    {
        "name": "segment-geospatial (SamGeo)", "layer": "零样本分割", "license": "MIT",
        "url": "https://github.com/opengeos/segment-geospatial",
        "read": "samgeo/samgeo.py 的 tiff_to_gpkg、文本提示如何接 Grounding DINO、CRS 如何保持",
        "maps_to": "labs/02_zero_shot",
    },
    {
        "name": "GeoAI", "layer": "全流程工具包", "license": "MIT",
        "url": "https://github.com/opengeos/geoai",
        "read": "数据下载 / 切图 / 训练 / 推理如何统一成一套 API",
        "maps_to": "labs/01_data + labs/03_baseline",
    },
    {
        "name": "TorchGeo", "layer": "训练框架", "license": "MIT",
        "url": "https://github.com/torchgeo/torchgeo",
        "read": "GeoDataset / GeoSampler 如何用空间索引做 CRS 对齐采样，Intersects/Union 数据集运算",
        "maps_to": "rs_lab/chips.py + labs/01_data",
    },
    {
        "name": "Raster Vision", "layer": "生产流水线", "license": "Apache-2.0",
        "url": "https://github.com/azavea/raster-vision",
        "read": "analyze→chip→train→predict→eval→bundle 的流水线抽象与模型打包",
        "maps_to": "labs/07_serve",
    },
    {
        "name": "Prithvi-EO-2.0", "layer": "基础模型", "license": "权重 Apache-2.0 / 代码 MIT",
        "url": "https://github.com/NASA-IMPACT/Prithvi-EO-2.0",
        "read": "多时相 MAE 预训练、时间与位置嵌入、下游任务头怎么接",
        "maps_to": "labs/04_foundation",
    },
    {
        "name": "TerraTorch", "layer": "微调框架", "license": "MIT",
        "url": "https://github.com/IBM/terratorch",
        "read": "ModelFactory 如何把 backbone_bands 与预训练权重对齐",
        "maps_to": "labs/04_foundation",
    },
    {
        "name": "Clay", "layer": "基础模型", "license": "Apache-2.0",
        "url": "https://github.com/Clay-foundation/model",
        "read": "波长自适应嵌入如何处理任意波段组合",
        "maps_to": "rs_lab/bands.py",
    },
    {
        "name": "Open-CD", "layer": "变化检测", "license": "Apache-2.0",
        "url": "https://github.com/likyoo/Open-CD",
        "read": "双时相数据管线、统一基准、模块化方法组合",
        "maps_to": "labs/05_change",
    },
    {
        "name": "OpenMMLab / MMSegmentation", "layer": "分割工具箱", "license": "Apache-2.0",
        "url": "https://github.com/open-mmlab/mmsegmentation",
        "read": "配置驱动实验、评估钩子、LoveDA 等遥感数据集内置",
        "maps_to": "labs/03_baseline",
    },
]

DATA_PRODUCTS = [
    {"name": "Microsoft Global ML Building Footprints", "kind": "建筑轮廓",
     "license": "CDLA Permissive 2.0", "note": "全球约 14 亿建筑，部分带高度/置信度"},
    {"name": "Google Open Buildings v3", "kind": "建筑轮廓",
     "license": "CC BY 4.0 或 ODbL", "note": "非洲/南亚/东南亚/拉美，不覆盖中国"},
    {"name": "Overture Maps buildings", "kind": "融合建筑",
     "license": "ODbL", "note": "融合 OSM/微软/谷歌/Esri，月度更新"},
    {"name": "ESA WorldCover", "kind": "10m 土地覆盖",
     "license": "CC BY 4.0", "note": "11 类；两期差异含算法版本差异，慎做变化分析"},
    {"name": "Esri 10m Land Cover / Dynamic World", "kind": "年度/近实时土地覆盖",
     "license": "见各自页面", "note": "Dynamic World 给类别概率而非硬标签"},
    {"name": "GlobeLand30", "kind": "30m 地表覆盖",
     "license": "见官方", "note": "国产，2000/2010/2020 基准年"},
]


def print_catalog():
    lines = ["上游项目（学完本项目后再去读源码）", "=" * 66]
    for item in UPSTREAM:
        lines.append(f"[{item['layer']}] {item['name']}  ({item['license']})")
        lines.append(f"  {item['url']}")
        lines.append(f"  读什么: {item['read']}")
    lines.append("")
    lines.append("可直接替换示例影像的公开成果")
    lines.append("=" * 66)
    for item in DATA_PRODUCTS:
        lines.append(f"  {item['name']:<42} {item['kind']} / {item['license']}")
        lines.append(f"      {item['note']}")
    return "\n".join(lines)


def stac_search_hint():
    """真实项目里替换合成影像的入口（本项目不强依赖网络）。"""
    return (
        "把 labs/01_data 的合成影像换成真实数据时，推荐 STAC：\n"
        "  from pystac_client import Client\n"
        "  cat = Client.open('https://earth-search.aws.element84.com/v1')\n"
        "  items = cat.search(collections=['sentinel-2-l2a'], intersects=aoi,\n"
        "                     datetime='2025-03-01/2025-09-30',\n"
        "                     query={'eo:cloud_cover': {'lt': 15}}).items()\n"
        "  # 用 odc.stac.load(..., groupby='solar_day') 去重同日重叠\n"
        "  # 然后务必走 rs_lab.bands.align_bands + normalize 再做推理"
    )
