# geoai-lab · 从项目里学会 AI 遥感全链路

一个**能在本机从头跑到尾**的学习型项目。把「拿影像 → 理解波段/CRS → 零样本分割 → 从零训练 → 冻结特征小样本微调 → 变化检测 → 评估 → 导出矢量 → 浏览器出图」串成一条流水线，每一步都能单独跑、都能看到产物。

不是把十个开源库装一遍，而是**自己写一个精简版内核**（`rs_lab/`），再在关键关卡上把 SamGeo、TorchGeo、Prithvi、Open-CD 这些成熟项目接进来对照。看得见内部，才叫学习。

---

## 为什么这么设计

本机实测环境（2026-12-07）：

| 项 | 状态 | 对项目的约束 |
|---|---|---|
| Python | 3.13.14 | 部分遥感库对 3.13 支持滞后，重模型关卡做成可选 |
| PyTorch | 2.15.0+**cpu** | 无 CUDA，所有实验必须能在 CPU 上跑完 |
| GPU | RTX 2060 6GB | 有卡但当前 torch 用不上；升级关卡再换 CUDA 版 torch |
| rasterio / shapely / matplotlib | 初始缺失 | 由 `.venv` 补齐，不污染全局 |
| PROJ / GDAL 数据目录 | QGIS 3.40 把 `PROJ_LIB` 指向旧版 proj.db，与 rasterio 自带 PROJ 冲突 | `rs_lab/_env.py` 在导入前自动重定向，不影响 QGIS |

> 上面最后一条是本机实际踩到的坑（`CRSError: DATABASE.LAYOUT.VERSION.MINOR = 4`）。
> 项目已经自动修掉，`labs/00_env/run.py` 会打印状态；细节见 `docs/TROUBLESHOOTING.md`。

因此定下三条原则：

1. **CPU-first**：`00→01→03→04→05→06→07→08` 全链路不依赖 GPU、不下载模型权重也能出结果。
2. **重模型是"升级关卡"不是"前置条件"**：SamGeo / Prithvi / Open-CD 装不上就自动降级到教学替身，流水线不中断，README 里讲清替身与真模型的差别。
3. **真 GIS 格式**：全程 GeoTIFF（带 CRS 与仿射变换）、GeoJSON、 GeoPackage，不用「假图片」糊弄过去。

---

## 快速开始

```bash
cd geoai-lab
uv venv --python 3.13 --system-site-packages .venv
uv pip install --python .venv rasterio shapely matplotlib pyyaml pillow
.venv/Scripts/python scripts/verify.py        # 自检
.venv/Scripts/python labs/00_env/run.py        # 环境体检
.venv/Scripts/python labs/01_data/run.py       # 生成示例影像
.venv/Scripts/python labs/08_capstone/run.py   # 一条命令跑完整链路
```

Windows 用 `.venv/Scripts/python`，Linux/macOS 用 `.venv/bin/python`。

跑完打开 `web/index.html`（双击即可，离线可用），能看到影像 + 提取矢量叠加，右上角有「下载 PNG」。

---

## 学习路线

| 阶段 | 你要搞懂的问题 | 跑什么 | 产出 | 对照的上游项目 |
|---|---|---|---|---|
| `00_env` | 我的环境能跑到哪一层？ | `run.py` | 分层依赖体检表 | — |
| `01_data` | 多波段、CRS、仿射变换到底是什么？ | `run.py` | 6 波段 GeoTIFF + 标签 + RGB 预览 | TorchGeo 的 `GeoDataset` / `GeoSampler` |
| `02_zero_shot` | 不训练为什么也能分割？代价是什么？ | `run.py` | 建筑/水体 GeoJSON | segment-geospatial (SamGeo) |
| `03_baseline` | 从零训一个模型，到底要多少标注？ | `run.py --epochs 5` | 权重 + 训练曲线 | MMSegmentation / U-Net |
| `04_foundation` | 预训练特征为什么能省标注？ | `run.py` | **少样本对比曲线**（核心实验） | Prithvi-EO-2.0 / TerraTorch |
| `05_change` | 两期影像怎么比？伪变化从哪来？ | `run.py` | 变化图斑 GeoJSON | Open-CD / ChangeFormer |
| `06_eval` | IoU 0.8 到底算好还是坏？ | `run.py` | 阈值曲线 + 混淆矩阵 + 误差图 | — |
| `07_serve` | 模型输出怎么变成 GIS 能用的成果？ | `run.py` | GeoJSON + 前端数据 `web/result.js` | Raster Vision 的 bundle |
| `08_capstone` | 把上面串起来 | `run.py` | 完整报告 `outputs/report.md` | 全链路 |

每个 `labs/xx/README.md` 都按「学什么 / 为什么 / 跑什么 / 观察什么 / 思考题」写，先看 README 再跑代码。

---

## 三层依赖，按需升级

```bash
# 第 1 层：核心（本项目默认，CPU 可跑）
uv pip install --python .venv rasterio shapely matplotlib pyyaml pillow torch

# 第 2 层：零样本真模型（需要 GPU 显存，建议 ≥8GB）
uv pip install --python .venv "segment-geospatial[text]"

# 第 3 层：基础模型 / 训练框架
uv pip install --python .venv torchgeo terratorch
# 注意：本机 torch 是 CPU 版，要吃 GPU 需先换成 CUDA 版
```

`02` 和 `04` 会自动探测依赖：装了就用真模型，没装就用教学替身，并在输出里明确标注用了哪条路。**别把替身的精度当成真模型的精度**。

---

## 目录

```
geoai-lab/
├── README.md              本文件：定位与路线
├── pyproject.toml         分层依赖声明
├── configs/lab.yaml       全局配置（路径 / 波段 / 模型 / 配色）
├── rs_lab/                自研核心库 —— 学习价值最高的部分
│   ├── _env.py            修复 QGIS / rasterio 的 PROJ 数据冲突
│   ├── config.py          配置加载与路径解析
│   ├── raster.py          GeoTIFF 读写、CRS、仿射变换
│   ├── bands.py           波段对齐、DN→反射率、归一化（最易踩坑处）
│   ├── chips.py           切片与滑窗推理、重叠拼接
│   ├── vector.py          栅格掩膜 → 矢量多边形 / GeoJSON
│   ├── metrics.py         IoU / F1 / 混淆矩阵 / 阈值扫描
│   ├── viz.py             科技蓝出图与 PNG 导出
│   ├── nets.py            手写 TinyUNet / LinearProbe / 训练循环（torch）
│   ├── synth.py           可复现的合成多光谱场景
│   └── catalog.py         上游项目与公开数据产品索引
├── labs/00..08/           九个递进实验，各带 README
├── web/index.html         900px 结果预览 + 下载 PNG
├── scripts/verify.py      一键自检
├── data/                  示例数据（由 01 生成）
└── outputs/               所有实验产物
```

---

## 四个贯穿全程的坑（项目里会反复遇到）

1. **波段顺序与归一化统计**：Prithvi 在 HLS 六波段固定序上预训练，拿 Sentinel-2 直接喂，效果差会伪装成"模型不行"。`rs_lab/bands.py` 把这个坑单独做成一个模块。
2. **许可分三份**：代码、模型权重、训练数据各自独立。本项目的合成数据随便用；真实项目里 LoveDA / LEVIR-CD 多为学术用途，商用要另查。
3. **精度口径**：所有指标都在自己的数据上算。类别不平衡时「准确率 95%」可能一个建筑都没提对，所以 `06_eval` 强制看 IoU/F1 和误差图。
4. **30m 预训练 ≠ 亚米级细节**：基础模型给的是语义表征，不是超分辨率。

---

## 这个项目和上一轮推荐的关系

| 上一轮的分层 | 在本项目里怎么学 |
|---|---|
| 零样本工具（SamGeo / GeoAI / DeepForest） | `02_zero_shot` 接入 + 教学替身对照 |
| 训练框架（TorchGeo / MMSegmentation / Raster Vision） | `01_data` 手写数据管道、`03_baseline` 手写训练循环、`07_serve` 手写导出 |
| 基础模型（Prithvi / Clay / DOFA） | `04_foundation` 用本地可复现实验讲清「冻结特征 + 轻量头」 |
| 变化检测（Open-CD / ChangeFormer） | `05_change` 从差分基线走到孪生网络 |
| 现成数据产品与商业平台 | `rs_lab/catalog.py` 索引，可直接替换 `01_data` 的合成影像 |

配套文档：`docs/ROADMAP.md`（学习节奏）、`docs/CONCEPTS.md`（概念速查）、`docs/UPSTREAM.md`（上游项目源码阅读顺序）、`docs/ANSWERS.md`（思考题参考要点）、`docs/TROUBLESHOOTING.md`（环境排错）。
