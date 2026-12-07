"""阶段 06：评估与误差分析。

核心结论：类别极不平衡时，accuracy 是最没用的指标。
本项目强迫你看 IoU/F1、阈值曲线、混淆矩阵和误差空间分布。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rs_lab import load_config, metrics, viz  # noqa: E402


def main():
    cfg = load_config()
    cfg.ensure_dirs()
    npz_path = cfg.file("outputs", "05_scores.npz")
    if not npz_path.exists():
        print("缺少变化得分，请先跑 labs/05_change/run.py")
        return 1
    data = np.load(npz_path)
    gt = data["gt"].astype(bool)
    names = [k for k in data.files if k != "gt"]

    print("=" * 66)
    print("阶段 06 | 评估与误差分析")
    print("=" * 66)
    print(f"正样本占比: {gt.mean() * 100:.2f}%  -> 全预测为背景可得 "
          f"accuracy={(~gt).mean() * 100:.2f}%，但 IoU=0")

    all_rows, summary = {}, {}
    for name in names:
        score = data[name]
        rows, best = metrics.sweep_threshold(score, gt)
        all_rows[name] = rows
        summary[name] = best
        print(f"  {name:<12} 最佳 F1={best['f1']:.3f} @ t={best['threshold']:.2f}  "
              f"(此时 IoU={best['iou']:.3f}, P={best['precision']:.3f}, R={best['recall']:.3f})")

    best_name = max(summary, key=lambda k: summary[k]["f1"])
    best = summary[best_name]
    score = data[best_name]
    pred = (score >= best["threshold"]).astype(np.uint8)
    print()
    print(f"选用方法: {best_name}，阈值 {best['threshold']:.2f}")

    cm = metrics.confusion_matrix(pred, gt.astype(np.uint8), 2)
    err = metrics.error_map(pred, gt)
    print(f"混淆矩阵 (行=真值, 列=预测):\n{cm}")
    print(f"误检 FP={int((err == 1).sum())} px, 漏检 FN={int((err == 2).sum())} px")

    viz.save_threshold_curve(all_rows[best_name], cfg.file("outputs", "06_threshold.png"),
                             title=f"阈值扫描 | {best_name}")
    viz.save_curves(
        {name: [r["f1"] for r in rows] for name, rows in all_rows.items()},
        cfg.file("outputs", "06_method_f1.png"),
        xlabel="threshold", ylabel="F1", title="三种差异度量的 F1 曲线对比",
        x_values=[r["threshold"] for r in all_rows[best_name]],
    )
    viz.save_confusion(cm, cfg.file("outputs", "06_confusion.png"),
                       ["background", "changed"], title="变化检测混淆矩阵")
    viz.save_error_map(err, cfg.file("outputs", "06_error_map.png"))

    payload = {
        "positive_ratio": float(gt.mean()),
        "trivial_accuracy": float((~gt).mean()),
        "best_method": best_name,
        "best": best,
        "confusion_matrix": cm.tolist(),
        "per_method_best": summary,
    }
    cfg.file("outputs", "06_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 阶段 06 评估报告",
        "",
        f"- 正样本占比: {gt.mean() * 100:.2f}%",
        f"- 全预测背景的 accuracy: {(~gt).mean() * 100:.2f}%（IoU=0，说明 accuracy 会骗人）",
        f"- 最佳方法: `{best_name}` @ t={best['threshold']:.2f}",
        f"- F1={best['f1']:.3f}  IoU={best['iou']:.3f}  "
        f"Precision={best['precision']:.3f}  Recall={best['recall']:.3f}",
        "",
        "产物: `06_threshold.png` / `06_method_f1.png` / `06_confusion.png` / `06_error_map.png`",
    ]
    cfg.file("outputs", "06_report.md").write_text("\n".join(lines), encoding="utf-8")
    print()
    print(f"报告      : {cfg.file('outputs', '06_report.md')}")
    print(f"阈值曲线  : {cfg.file('outputs', '06_threshold.png')}")
    print("下一步    : labs/07_serve/run.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
