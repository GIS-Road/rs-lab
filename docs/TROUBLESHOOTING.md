# 排错手册

## 依赖与环境

**`CRSError: ... proj.db contains DATABASE.LAYOUT.VERSION.MINOR = 4 whereas a number >= 6 is expected`（本机实际踩到）**

装过 QGIS 3.40 的 Windows 机器上，系统环境变量 `PROJ_LIB` / `GDAL_DATA`
指向 QGIS 自带旧版 PROJ 数据库，而 rasterio wheel 自带新版 PROJ，两者不兼容。
本项目已在 `rs_lab/_env.py` 里自动处理：**在 import rasterio 之前**把
`PROJ_LIB` / `PROJ_DATA` / `GDAL_DATA` 改指到 rasterio 包内的
`proj_data` / `gdal_data`。只影响当前 Python 进程，不会动 QGIS 本身。

`labs/00_env/run.py` 会打印 `PROJ 数据` 一行供确认。
如果你在自己的其它项目里遇到同样报错，把 `rs_lab/_env.py` 抄过去，
或在脚本最开头加：

```python
import os, rasterio, pathlib
os.environ["PROJ_LIB"] = str(pathlib.Path(rasterio.__file__).parent / "proj_data")
os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"]
```

**`ImportError: 缺少 rasterio`**
```bash
uv venv --python 3.13 --system-site-packages .venv
uv pip install --python .venv rasterio shapely matplotlib pyyaml pillow
```
Windows 之后一律用 `.venv/Scripts/python`，不要混用系统 `python`。
若 `import rs_lab` 仍失败，检查有没有把项目根加进 `sys.path`（各 run.py 顶部已处理）。

**Python 3.13 装不上 torchgeo / GDAL 系全家桶**
3.13 较新，部分遥感库的 wheel 发布滞后。本项目核心链路不依赖它们。
要上重模型，建议另建 Python 3.11/3.12 环境：
```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312 torch torchgeo terratorch segment-geospatial
```

**有 RTX 2060 但 `torch.cuda.is_available()` 为 False**
当前装的是 `2.15.0+cpu`。需要 CUDA 版 torch（按官网选择器取对应 CUDA 版本的索引）：
```bash
uv pip install --python .venv torch --index-url https://download.pytorch.org/whl/cu121
```
6GB 显存偏紧：用 `vit_b`、小 batch、冻结 backbone；SamGeo 官方建议 ≥8GB。

**matplotlib 中文显示为方块**
`rs_lab/viz.py` 已设 `Microsoft YaHei / SimHei / DejaVu Sans`。
Linux 上若无中文字体，装 `fonts-noto-cjk` 或改用英文标题。

## 数据与坐标

**GeoJSON 导入 QGIS 后位置不对**
GeoJSON 规范默认 CRS84 (EPSG:4326)，本项目保留 `EPSG:32649` 投影坐标，
collection 里写了 `crs` 字段作提示。导入时手动指定 CRS，或先转 4326：
```python
import geopandas as gpd
gdf = gpd.read_file("outputs/02_features.geojson").set_crs("EPSG:32649")
gdf.to_crs("EPSG:4326").to_file("outputs/02_wgs84.geojson", driver="GeoJSON")
```

**喂真模型后效果莫名很差**
九成是波段问题。依次检查：波段顺序（`bands.align_bands`）、
DN→反射率（scale）、归一化统计（HLS mean/std）、分辨率与时间相位。
30m 预训练权重不会凭空产生亚米级细节。

**变化检测整景都是变化**
先看是不是光照/季节造成的乘性差异（`05` 的 `naive_diff` 就是反例），
再看两期影像有没有严格配准。换 `log_ratio` 或 `ndbi_diff` 试试。

## 前端与产物

**双击 `web/index.html` 一片空白**
`web/result.js` 或 `preview_base.png` 不存在。跑：
```bash
.venv/Scripts/python labs/08_capstone/run.py
```
为什么用 `.js` 而不是 `.json`：`file://` 下 `fetch()` 本地 JSON 会被 CORS 拦掉，
`<script src>` 不受此限制。

**下载 PNG 按钮没反应**
部分浏览器对 `canvas.toDataURL` 的自动下载有限制，右键图片另存为即可；
或起个本地服务：`python -m http.server 8000 -d web`。

**精度数字异常高/低**
本项目是合成数据，指标只用于教学。检查 `outputs/06_report.json` 里的
`positive_ratio` 与 `trivial_accuracy`，确认没被类别不平衡骗到。

## 训练

**CPU 上 03/04 太慢**
加 `--quick`，或调小 `--steps` / `--epochs`；`rs_lab/nets.py` 里 `base=16`
也可降到 8。`torch.set_num_threads(2)` 已在脚本里设置，避免抢占全部核心。

**loss 降了但 IoU 不动**
多半是类别不平衡。`class_weights()` 是否生效？验证集是不是按空间块划分的？
打印一次逐类 `support` 看看某类是不是一个像素都没学到。

**04 里"冻结"后结果还是不稳定**
检查 `LinearProbe.train()` 里的 `self.encoder.eval()` ——
BatchNorm 的 running stats 不受 `requires_grad=False` 约束，
忘掉这行就等于没冻结干净。
