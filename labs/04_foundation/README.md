# 04 · 冻结特征 vs 从零训练（核心实验）

**学什么**：遥感基础模型（Prithvi / Clay / DOFA）到底在解决什么问题。

**为什么**：这是整个项目最值得跑的一个实验。不需要下载 600M 权重、
不需要 GPU，就能在本地 CPU 上复现「基础模型」的完整范式：

1. **自监督预训练**：预测 NDWI / NDBI / NDVI 三个物理指数图。
   指数可直接从影像算出，**零人工标注**，但编码器被迫学会区分水体/建筑/植被，
   比单纯去噪重建更接近真实基础模型的预训练目标；
2. **冻结编码器 + 1×1 线性头**：只训 head，对应 `LinearProbe`；
3. **对照组**：同样标注量、同样步数，从零训练完整网络。

真模型和你在这里写的差别只有**规模**和**预训练数据量**，范式一模一样。

**跑什么**

```bash
.venv/Scripts/python labs/04_foundation/run.py
.venv/Scripts/python labs/04_foundation/run.py --quick
.venv/Scripts/python labs/04_foundation/run.py --repeats 5   # 多跑几次，结论更稳
.venv/Scripts/python labs/04_foundation/run.py --use-prithvi  # 探测 terratorch
```

**每个配置默认重复 3 次取均值**。只跑一次时，4 块标注这种极小样本的结果
完全可能被初始化运气主导，甚至让曲线反过来。这本身就是重要的一课：
小样本实验不报告方差，等于没做实验。

**观察什么**

`outputs/04_few_shot.png` 是两条曲线的对比（横轴标注量 4 / 16 / 64 块）：

- 标注极少时，从零训练基本在瞎猜，冻结特征已经"见过"影像结构；
- **固定训练预算**下，从零训练几十步内几乎不收敛，差距会随样本量拉大；
  给足训练步数后两条曲线才会靠拢，代价是算力。
  所以预训练买的是**标注成本 + 收敛速度**，不是精度上限 —— 别把结论记反了。

另外注意 `LinearProbe.train()` 里那行 `self.encoder.eval()`：
冻结参数 ≠ 冻结 BN 的 running stats，这个细节在真实微调里经常翻车。

**接真权重（装好 CUDA 版 torch 后）**

```bash
uv pip install --python .venv torchgeo terratorch
```

```python
from terratorch.models import PrithviModelFactory
model = PrithviModelFactory.build_model(
    task="segmentation",
    backbone="prithvi_eo_v2_300",          # 300M；600M 为 prithvi_eo_v2_600
    backbone_pretrained=True,
    backbone_bands=["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"],
    decoder="FCN", num_classes=4,
)
```

**接之前必须先过 `rs_lab/bands.py`**：Prithvi 在 HLS 30m 六波段固定序 + 特定
均值方差上预训练，拿 Sentinel-2 直接喂，波段错位和未归一化会伪装成"模型不行"。
还有一条常识：30m 预训练给的是语义表征，**不是**亚米级细节。

**思考题**

1. 如果预训练数据和你的业务区域差异极大（如热带雨林 vs 西北戈壁），优势还在吗？
2. 解冻最后几层做 full fine-tune，什么情况下反而比冻结更差？
3. Clay / DOFA 的"任意波段"能力，解决的正是本阶段 `align_bands` 里的哪个痛点？

**下一步**：`labs/05_change/run.py`
