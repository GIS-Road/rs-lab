# 01 · 数据、波段、CRS

**学什么**：遥感影像和普通图片到底差在哪；波段顺序、DN→反射率、仿射变换、切片。

**为什么**：这是后面所有坑的源头。绝大多数"模型效果差"其实是数据没对齐：
波段顺序错了、拿 DN 当反射率喂了、两期影像没配准、切片边界没处理。

**跑什么**

```bash
.venv/Scripts/python labs/01_data/run.py
```

生成 5 个 GeoTIFF：T1/T2 六波段影像、两期地物真值、变化真值。
数据由 `rs_lab/synth.py` 合成，**可复现、无需网络、真值精确已知**。
每类地物有刻意设计的光谱（建筑 SWIR 高、水体 GREEN 高 NIR 低、植被 NIR 高），
所以 NDWI / NDBI / NDVI 真的能分开它们。

**观察什么**

1. `raster.describe()` 打印的 CRS 与 transform —— PNG 没有这两样，像素就没有地理位置。
2. `bands.diagnose()` 的输出：示例影像波段名是 `NIR/SWIR1`，
   Prithvi 的 HLS 是 `NIR_NARROW/SWIR_1`，靠 `aliases` 才能自动对齐。
3. 四类地物的 NDWI / NDBI 均值。比值型指数对乘性光照不敏感，05 会用到这个性质。
4. `stride(32) < size(64)` 时切片数变多，重叠是为了推理时消除接缝。

**思考题**

1. 把 `resolution_m` 从 2.0 改成 10.0，CRS 不变，导出的多边形 `area_m2` 会怎么变？为什么？
2. 为什么拉伸显示用 2%/98% 百分位而不是 min/max？
3. 换成真实 Sentinel-2 时，除了波段名，还有哪三样东西必须对齐？
   （提示：尺度、分辨率、时间/云量。入口见 `rs_lab/catalog.stac_search_hint()`）

**下一步**：`labs/02_zero_shot/run.py`
