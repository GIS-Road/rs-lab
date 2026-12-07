# 00 · 环境体检

**学什么**：搞清楚这台机器能跑到项目的哪一层，避免后面卡在依赖上。

**为什么**：AI 遥感的工具链依赖特别重（GDAL/rasterio/PyTorch/CUDA/模型权重），
而且互相之间版本敏感。先把边界划清楚，比装到一半报错再回头查省事得多。

**跑什么**

```bash
.venv/Scripts/python labs/00_env/run.py
```

**观察什么**

- 三层依赖：核心（必装）、训练（torch）、升级关卡（SamGeo / TorchGeo / TerraTorch）。
- `CUDA 可用` 那一行。本机 torch 是 CPU 版，所以 answers 里所有实验都按 CPU 设计。
- 如果核心依赖有 MISSING，按脚本最后给出的两条命令补齐。

**思考题**

1. 有显卡 ≠ 能用 GPU。要让 PyTorch 吃到 RTX 2060，除了显卡驱动还缺什么？
2. 为什么 Python 3.13 上装 `torchgeo` 比装 `rasterio` 更容易出问题？
   （提示：想想依赖链深度和 wheel 发布节奏。）

**下一步**：`labs/01_data/run.py`
