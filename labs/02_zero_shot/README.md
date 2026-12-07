# 02 · 零样本分割（可插拔真模型）

**学什么**：不训练也能分割的原理与代价；模型输出怎么变成 GIS 矢量。

**为什么**：这是落地最快的一层。真实项目里 `segment-geospatial (SamGeo)`
用一句 "building" 就能出建筑轮廓，但本机 torch 是 CPU 版、显存 6GB 偏紧，
所以项目把它做成**升级关卡**：装得上就用真模型，装不上走教学替身，
两条路输出格式完全一致，后面的 05/06/07 一行都不用改。

**跑什么**

```bash
.venv/Scripts/python labs/02_zero_shot/run.py          # 教学替身
.venv/Scripts/python labs/02_zero_shot/run.py --sam    # 尝试真 SamGeo，失败自动回退
```

**两条路的差别（务必分清）**

| | 教学替身 | 真 SamGeo |
|---|---|---|
| 原理 | NDWI/NDBI/NDVI 阈值规则 | SAM 视觉大模型 + 文本/点提示 |
| 依赖 | numpy，CPU 秒级 | GPU + 权重下载，官方建议 ≥8GB 显存 |
| 泛化 | 只对设计好的地物有效 | 开放类别，换个词就能提别的 |
| 精度数字 | **不能当作真模型水平** | 需在自己的影像上抽片自检 |

**接真模型的正确姿势**（装好 CUDA 版 torch 后）

```bash
uv pip install --python .venv "segment-geospatial[text]"
```

```python
from samgeo import SamGeo
sam = SamGeo(model_type="vit_b")
sam.generate("data/demo_t1.tif", output="outputs/mask.tif", text_prompt="building")
sam.tiff_to_gpkg("outputs/mask.tif", "outputs/buildings.gpkg")
```

不同版本的 `generate` 签名有差异，以官方文档 `samgeo.gishub.org` 为准。
本项目 `run.py` 的 `try_samgeo()` 已写好探测与异常回退，你可以直接改它。

**为什么拿不到满分**：合成影像里特意混了「深色屋顶（光谱像裸土）」和
「水泥硬化地面（光谱像建筑）」，标签仍是各自真实类别。
规则分割会在这里系统性出错 —— 这正是真实遥感里最经典的建筑/裸土混淆，
也是 03/04 要训练模型的原因。跑完看 `02_triptych.png` 里的红蓝碎斑。

**观察什么**

1. `metrics.format_report()`：类别不平衡时 accuracy 会很好看，IoU 才诚实。
2. 导出的 GeoJSON 保留 `EPSG:32649` 投影坐标。**GeoJSON 规范默认 CRS84**，
   导入 QGIS 必须手动指定 CRS —— 这是矢量导出第一大坑。
3. `min_area_px=12` 过滤掉碎斑，相当于最朴素的后处理。

**思考题**

1. 为什么 NDWI 是比值，就能抗住 T1/T2 之间的整体光照差异？（05 会验证）
2. 文本提示分割和光谱阈值，谁的失败模式更容易被发现？为什么？
3. 建筑轮廓要交付给规划部门，除了几何，还应该带哪些属性？

**下一步**：`labs/03_baseline/run.py`
