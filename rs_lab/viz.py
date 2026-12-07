"""科技蓝风格的出图与 PNG 导出。默认 900px 宽，适配图文排版。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#0C447C", "#185FA5", "#378ADD", "#5BA3E8", "#85B7EB", "#B5D4F4"]
CLASS_COLORS = np.array(
    [[241, 239, 232], [24, 95, 165], [55, 138, 221], [99, 153, 34]], dtype=np.uint8
)


def setup_style():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.edgecolor"] = "#B5D4F4"
    plt.rcParams["figure.facecolor"] = "white"


def _finish(fig, path, width_px=900):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def colorize_mask(mask, colors=None):
    palette = CLASS_COLORS if colors is None else np.asarray(colors, dtype=np.uint8)
    arr = np.asarray(mask).astype(int)
    return palette[np.clip(arr, 0, len(palette) - 1)]


def save_triptych(rgb, gt, pred, path, title="影像 / 真值 / 预测", width_px=900):
    """三联图：原影像、真值、预测。对比是最快的误差分析。"""
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(width_px / 100, 3.4))
    panels = [
        (np.asarray(rgb), "原始影像"),
        (colorize_mask(gt), "真值标签"),
        (colorize_mask(pred), "模型预测"),
    ]
    for ax, (img, label) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(label, color="#0C447C", fontsize=11)
        ax.axis("off")
    fig.suptitle(title, color="#0C447C", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return _finish(fig, path)


def save_curves(series, path, xlabel="epoch", ylabel="score", title="训练曲线",
                width_px=900, x_values=None):
    """series: {名称: [数值...]}；x_values 给定时用真实横轴刻度（如标注量、阈值）。"""
    setup_style()
    fig, ax = plt.subplots(figsize=(width_px / 100, 3.6))
    first = next(iter(series.values()))
    xs = list(x_values) if x_values is not None else list(range(1, len(first) + 1))
    for idx, (name, values) in enumerate(series.items()):
        ax.plot(xs[: len(values)], values, marker="o", markersize=3,
                linewidth=1.8, color=PALETTE[idx % len(PALETTE)], label=name)
    if x_values is not None:
        ax.set_xticks(xs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color="#0C447C", fontsize=13)
    ax.grid(alpha=0.25, color="#85B7EB")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return _finish(fig, path)


def save_bars(labels, values, path, ylabel="score", title="方法对比", width_px=900):
    """分类比较用柱状图，别用只有三个点的折线。"""
    setup_style()
    fig, ax = plt.subplots(figsize=(width_px / 100, 3.6))
    positions = np.arange(len(labels))
    bars = ax.bar(positions, values, width=0.5,
                  color=[PALETTE[i % len(PALETTE)] for i in range(len(labels))])
    ax.set_xticks(positions, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color="#0C447C", fontsize=13)
    ax.grid(axis="y", alpha=0.25, color="#85B7EB")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{value:.3f}", ha="center", va="bottom", fontsize=10, color="#0C447C")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return _finish(fig, path)


def save_threshold_curve(rows, path, title="阈值扫描：判定阈值本身就是超参数", width_px=900):
    setup_style()
    xs = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(width_px / 100, 3.6))
    for key, color in [("iou", PALETTE[1]), ("f1", PALETTE[3]), ("precision", PALETTE[4]), ("recall", PALETTE[5])]:
        ax.plot(xs, [r[key] for r in rows], linewidth=1.8, color=color, label=key)
    best = max(rows, key=lambda r: r["f1"])
    ax.axvline(best["threshold"], color="#A32D2D", linestyle="--", linewidth=1.2,
               label=f"最佳 F1 @ {best['threshold']:.2f}")
    ax.set_xlabel("threshold")
    ax.set_ylabel("score")
    ax.set_title(title, color="#0C447C", fontsize=13)
    ax.grid(alpha=0.25, color="#85B7EB")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    return _finish(fig, path)


def save_confusion(cm, path, labels, title="混淆矩阵（行=真值，列=预测）", width_px=900):
    setup_style()
    fig, ax = plt.subplots(figsize=(width_px / 100, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    total = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            rate = cm[i, j] / max(total[i, 0], 1)
            ax.text(j, i, f"{cm[i, j]}\n{rate:.0%}", ha="center", va="center",
                    fontsize=9, color="#0C447C" if rate < 0.5 else "white")
    ax.set_title(title, color="#0C447C", fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return _finish(fig, path)


def save_error_map(err, path, title="误差分布（蓝=误检，红=漏检）", width_px=900):
    setup_style()
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(["#F1EFE8", "#185FA5", "#C0392B"])
    fig, ax = plt.subplots(figsize=(width_px / 100, 4.0))
    ax.imshow(err, cmap=cmap, vmin=0, vmax=2)
    ax.set_title(title, color="#0C447C", fontsize=13)
    ax.axis("off")
    fig.tight_layout()
    return _finish(fig, path)
