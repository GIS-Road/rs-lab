# 上游项目源码阅读顺序

本项目手写了一遍精简内核，**现在**再去读工业级实现，才知道人家多做了什么。
按下面顺序读，每读一个都回到 `rs_lab/` 里找对应模块对照。

`python -c "from rs_lab import catalog; print(catalog.print_catalog())"` 可打印完整索引。

## 第一梯队：和本项目直接对应

**1. TorchGeo** — https://github.com/torchgeo/torchgeo （MIT，PyTorch 域库 + OSGeo 项目）

对照 `rs_lab/chips.py` + `labs/01_data`。
重点看：`GeoDataset` / `GeoSampler` 如何用空间索引做 CRS 对齐采样；
`&` / `|` 运算符怎么组合不同 CRS、不同分辨率的数据集；
多光谱预训练权重的 `multi-weight` API 如何记录传感器与波段元数据。
你会立刻发现自己写的 `iter_chips` 少了「按地理坐标而非数组下标取窗口」这一层。

**2. segment-geospatial (SamGeo)** — https://github.com/opengeos/segment-geospatial （MIT）

对照 `labs/02_zero_shot` + `rs_lab/vector.py`。
重点看：`tiff_to_gpkg` 怎么保持投影；文本提示如何经 Grounding DINO 变成框提示；
大图分块推理与结果合并；QGIS 插件和 REST API 的接口设计。
这一项的工程完成度是所有零样本工具里最高的。

**3. Prithvi-EO-2.0 + TerraTorch** — https://github.com/NASA-IMPACT/Prithvi-EO-2.0

对照 `labs/04_foundation` + `rs_lab/bands.py`。
重点看：多时相 3D MAE 预训练、时间与位置嵌入；
`ModelFactory` 怎么用 `backbone_bands` 把权重和输入波段对齐。
读完你会明白 04 里那个去噪自编码器只是同一个思想的极小版本。

## 第二梯队：工程化与专项

**4. Raster Vision** — https://github.com/azavea/raster-vision （Apache-2.0）
对照 `labs/07_serve`。看 `analyze→chip→train→predict→eval→bundle` 的流水线抽象。
注意：它最后发版停在 2024-08，但仓库仍有提交，属于「代码活着、发版滞后」。

**5. Open-CD** — https://github.com/likyoo/Open-CD （Apache-2.0）
对照 `labs/05_change`。看双时相数据管线、统一基准与模块化方法组合。

**6. MMSegmentation** — https://github.com/open-mmlab/mmsegmentation
对照 `labs/03_baseline`。看配置驱动实验与评估钩子，理解为什么工业界不爱手写训练循环。

**7. Clay / DOFA** — 波长自适应任意波段，对照 `rs_lab/bands.py` 的 `align_bands`。
它解决的就是「我的波段和预训练对不上」这个痛点。

## 第三梯队：现成成果与平台

**数据产品**（可直接替换 01 的合成影像）：
Microsoft Global ML Building Footprints（CDLA Permissive 2.0）、
Google Open Buildings v3（不覆盖中国）、Overture Maps（ODbL）、
ESA WorldCover 10m（CC BY 4.0）、Esri 10m 年度土地覆盖、Dynamic World、
国产 GlobeLand30。许可与覆盖范围见 `rs_lab/catalog.py`。

**商业/云平台**：
Esri ArcGIS 预训练模型库（100+ 模型，官方文档有版本更新日志）；
航天宏图 PIE-Engine AI / 天权大模型；商汤 SenseEarth / SenseRemoteLayers；
中科星图低空智能体。这类平台精度经过行业验证，但厂商公开口径的数字
必须在自己的影像上抽片复核。

## 读源码时的三个问题

1. 它替我处理了哪个我没处理的边界情况？（通常是 CRS、nodata、大图、云量）
2. 它的接口契约是什么？（输入/输出的坐标、波段、dtype 有没有写死）
3. 它的许可允许我商用吗？代码、权重、数据要分别查。
