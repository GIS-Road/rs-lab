# 学习节奏建议

按"先跑通、再拆开、最后替换"三段走。每段都有明确的检查点，别跳。

## 第 1 段：把链路跑通（一次坐下来就能完成）

| 顺序 | 做什么 | 检查点 |
|---|---|---|
| 1 | `scripts/verify.py` | 6/6 通过 |
| 2 | `labs/00_env/run.py` | 知道自己缺哪层依赖 |
| 3 | `labs/01_data/run.py`，读 `01_summary.txt` | 能说清 CRS、transform、DN→反射率 |
| 4 | `labs/02_zero_shot/run.py` | 拿到 GeoJSON，能在 QGIS 里指定 CRS 打开 |
| 5 | `labs/08_capstone/run.py`（快速模式） | `outputs/report.md` 生成，双击 `web/index.html` 看到叠加图 |

**这一段的唯一目标**：看见数据从头到尾怎么变形。训练阶段跑得慢也不用等，
先看产物长什么样。

## 第 2 段：拆开关键环节

| 顺序 | 做什么 | 要能回答 |
|---|---|---|
| 1 | `03_baseline` ＋读 `rs_lab/nets.py` | 一次 forward/backward 里张量形状怎么变？ |
| 2 | 注释掉 `class_weights` 重跑 | 类别不平衡怎么让模型偷懒？ |
| 3 | `04_foundation` ＋看 `04_few_shot.png` | 预训练省的是标注还是精度上限？ |
| 4 | `05_change` 三种度量对比 | 伪变化为什么出现？比值为什么更稳？ |
| 5 | `06_eval` 四张图 | 为什么 accuracy 不能单独报？ |

**这一段的唯一目标**：能解释每个数字是怎么算出来的。看不懂就打断点进
`rs_lab/metrics.py`，它全是 numpy，没有黑盒。

## 第 3 段：替换成真实世界的组件

按风险从低到高：

1. **换数据**（最安全）：用 `rs_lab/catalog.stac_search_hint()` 拉一景真实
   Sentinel-2，替换合成 GeoTIFF。记得重跑 `bands.align_bands` 与 `normalize`。
2. **换评估**：加空间交叉验证（按地块划分，不按像素随机划分），看指标掉多少。
3. **换零样本模型**：装 CUDA 版 torch → `segment-geospatial` → `--sam`。
4. **换编码器**：`terratorch` + Prithvi-EO-2.0 权重复跑 04。
5. **换变化检测**：Open-CD / ChangeFormer，用 LEVIR-CD 做基准。

每换一处，**回到 `06_eval` 重跑一遍**。换模型不退化的前提是有同一套评估口径。

## 常见误区

- 一上来就装全套重依赖，卡在环境三天，什么也没学到。
- 直接拿论文里的 SOTA 数字当自己的预期，不看数据集和分辨率口径。
- 只看精度数字，不看误差空间分布 —— 而后者才告诉你该改数据还是改模型。
- 把本项目合成数据上的指标写进任何对外材料。它只用于教学。
