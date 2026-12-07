"""评估指标。全部手写 numpy，避免把「评估」变成黑盒调用。

重点：类别不平衡时 accuracy 会骗人。遥感里背景常占 80%+，
一个什么都不预测的模型也能拿到 90% 准确率，所以必须看 IoU / F1。
"""
from __future__ import annotations

import numpy as np


def binary_confusion(pred, gt):
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)
    return {
        "tp": int(np.logical_and(p, g).sum()),
        "fp": int(np.logical_and(p, ~g).sum()),
        "fn": int(np.logical_and(~p, g).sum()),
        "tn": int(np.logical_and(~p, ~g).sum()),
    }


def _safe(num, den):
    return float(num) / den if den > 0 else 0.0


def scores_from_confusion(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    return {
        "iou": _safe(tp, tp + fp + fn),
        "f1": _safe(2 * tp, 2 * tp + fp + fn),
        "precision": _safe(tp, tp + fp),
        "recall": _safe(tp, tp + fn),
        "accuracy": _safe(tp + tn, tp + tn + fp + fn),
        **c,
    }


def binary_scores(pred, gt):
    return scores_from_confusion(binary_confusion(pred, gt))


def multiclass_report(pred, gt, n_classes, names=None):
    """逐类 IoU/F1 + 宏平均 + 总体准确率。"""
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    labels = list(names or [f"class_{i}" for i in range(n_classes)])
    report = {}
    ious = []
    for idx in range(n_classes):
        entry = binary_scores(pred == idx, gt == idx)
        entry["support"] = int((gt == idx).sum())
        report[labels[idx] if idx < len(labels) else str(idx)] = entry
        if entry["support"] > 0:
            ious.append(entry["iou"])
    report["macro_iou"] = float(np.mean(ious)) if ious else 0.0
    report["overall_accuracy"] = float((pred == gt).mean())
    return report


def sweep_threshold(scores, gt, thresholds=None):
    """扫描判定阈值，找 F1 / IoU 最优点。教学：阈值本身就是个超参数。"""
    scores = np.asarray(scores, dtype=np.float32)
    gt = np.asarray(gt).astype(bool)
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for t in thresholds:
        row = {"threshold": round(float(t), 3)}
        row.update(binary_scores(scores >= t, gt))
        rows.append(row)
    best = max(rows, key=lambda r: r["f1"])
    return rows, best


def confusion_matrix(pred, gt, n_classes):
    pred = np.asarray(pred).astype(int)
    gt = np.asarray(gt).astype(int)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    mask = (gt >= 0) & (gt < n_classes) & (pred >= 0) & (pred < n_classes)
    np.add.at(cm, (gt[mask], pred[mask]), 1)
    return cm


def error_map(pred, gt):
    """0=正确 1=误检(FP) 2=漏检(FN)。用来定位模型到底错在哪类地物。"""
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)
    out = np.zeros(p.shape, dtype=np.uint8)
    out[np.logical_and(p, ~g)] = 1
    out[np.logical_and(~p, g)] = 2
    return out


def format_report(report):
    lines = ["类别                IoU     F1   精确率  召回率   像素数"]
    lines.append("-" * 58)
    for key, value in report.items():
        if not isinstance(value, dict):
            continue
        lines.append(
            f"{key:<18} {value['iou']:.3f}  {value['f1']:.3f}  "
            f"{value['precision']:.3f}  {value['recall']:.3f}  {value['support']:>8d}"
        )
    lines.append("-" * 58)
    lines.append(f"宏平均 IoU        : {report['macro_iou']:.3f}")
    lines.append(f"总体 accuracy     : {report['overall_accuracy']:.3f}  <- 类别不平衡时会骗人")
    return "\n".join(lines)
