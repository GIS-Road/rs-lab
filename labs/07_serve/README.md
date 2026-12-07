# 07 · 导出与服务

**学什么**：模型输出怎么变成别人能用的成果；接口契约比模型更重要。

**为什么**：一个 `.pt` 权重文件对业务方没有意义。可交付的是
**带正确坐标系的矢量图层**、能在浏览器打开的预览、能集成进系统的接口。
这一层对应 Raster Vision 的 `bundle`、ArcGIS 的模型包、PIE-Engine 的发布流程。

**跑什么**

```bash
.venv/Scripts/python labs/07_serve/run.py
```

**四种交付形态**

| 形态 | 产物 | 给谁 |
|---|---|---|
| GeoJSON | `outputs/02_features.geojson`、`05_changes.geojson` | 前端 / 通用交换 |
| GeoPackage | `outputs/07_features.gpkg`（装了 geopandas 才有） | QGIS / ArcGIS |
| 静态预览 | `web/result.js` + `preview_base.png` | 浏览器，双击即开 |
| REST 骨架 | `outputs/07_api_example.py` | 业务系统集成 |

**两个工程细节**

1. 前端数据写成 **`result.js`**（`window.LAB_RESULT = ...`）而不是 `result.json`，
   因为 `file://` 打开时 `fetch()` 本地 JSON 会被浏览器 CORS 拦掉。
2. `vector.to_pixel_coords()` 用 `~transform` 把投影坐标反算成像素坐标，
   前端才能在底图上直接叠加，而GeoJSON 本身仍保留真实 CRS 属性。

**思考题**

1. 如果业务方要的是"逐栋建筑带面积和置信度"，属性表还缺什么？
2. 为什么把推理封成 REST，比让每个人都装一遍 PyTorch 环境更现实？
3. 数据不出内网的单位，这一层应该落在哪？（对照国产平台和本地部署）

**下一步**：`labs/08_capstone/run.py`，或直接双击 `web/index.html`
