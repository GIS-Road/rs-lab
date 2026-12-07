# 08 · 全链路串跑

**学什么**：把前七个阶段连成一条可重复执行的流水线，并形成交付报告。

**为什么**：分阶段学完容易"每步都懂、整体没概念"。
这一步让你看见数据是怎么一路变形的：
`GeoTIFF → 掩膜 → GeoJSON → 指标 → 图层 → 报告`。

**跑什么**

```bash
.venv/Scripts/python labs/08_capstone/run.py          # 快速模式（训练步数减半）
.venv/Scripts/python labs/08_capstone/run.py --full   # 完整步数
```

**观察什么**

- 每个阶段的 stdout 被存到 `outputs/08_log_*.txt`，失败也能定位。
- `outputs/report.md` 汇总：各阶段状态、从零训练 IoU、小样本对比表、
  变化检测最佳阈值、产物清单。
- 双击 `web/index.html` 看最终结果，右上角可导出 900px PNG。

**学完之后建议做三次替换**（这才是从"跑通"到"会用"）

1. 把 `rs_lab/synth.py` 的合成影像换成真实 Sentinel-2
   （`rs_lab/catalog.stac_search_hint()` 给了 STAC 入口）。
2. 把 `02` 的规则分割换成真 SamGeo，把 `04` 的本地编码器换成 Prithvi 权重。
3. 把 `05` 的指数差分换成 Open-CD / ChangeFormer，用 LEVIR-CD 做基准。

每替换一处，都回到 `06_eval` 重新跑一遍评估 ——
**别因为换了更火的模型就跳过指标**，这是最容易退化的地方。
