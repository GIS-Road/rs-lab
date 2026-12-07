"""阶段 03：从零训练一个分割模型。

目的不是刷精度，而是亲身体会：标注从哪来、训练循环里发生了什么、
类别不平衡怎么让模型「偷懒」。04 会拿它当对照组。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rs_lab import chips, load_config, metrics, raster, viz  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=30, help="每轮训练步数")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    cfg.ensure_dirs()
    try:
        import torch
        from rs_lab import nets
    except ImportError:
        print("缺少 torch，跳过本阶段：uv pip install --python .venv torch")
        return 1

    torch.set_num_threads(2)
    torch.manual_seed(int(cfg["seed"]))
    m = cfg.section("model")
    epochs = args.epochs or int(m["epochs"])
    steps = max(6, args.steps // 2) if args.quick else int(args.steps)

    image, _ = raster.read_geotiff(cfg.file("data", "demo_t1.tif"))
    gt, _ = raster.read_geotiff(cfg.file("data", "demo_mask_t1.tif"))
    gt = gt[0]
    X, Y = chips.extract_labeled_chips(
        image, gt, int(m["chip_size"]), int(m["stride"]), min_foreground=0.0
    )
    rng = np.random.default_rng(int(cfg["seed"]))
    perm = rng.permutation(len(X))
    n_val = max(1, int(len(X) * float(m["val_ratio"])))
    X_train, Y_train = X[perm[n_val:]], Y[perm[n_val:]]
    X_val, Y_val = X[perm[:n_val]], Y[perm[:n_val]]

    print("=" * 66)
    print("阶段 03 | 从零训练 TinyUNet")
    print("=" * 66)
    print(f"样本      : 共 {len(X)} 块，训练 {len(X_train)}，验证 {len(X_val)}")
    print(f"配置      : epochs={epochs}, steps/epoch={steps}, lr={m['lr']}, CPU")
    print("  观察点  : 背景像素占多数 -> 已按频率倒数做类别加权")

    model = nets.TinyUNet(in_ch=image.shape[0], n_classes=4, base=16)
    losses, ious = [], []
    for epoch in range(epochs):
        loss = nets.train_segmentation(
            model, X_train, Y_train, steps, float(m["lr"]), 4, seed=int(cfg["seed"]) + epoch
        )
        losses.extend(loss)
        pred = nets.predict_labels(model, image)
        report = metrics.multiclass_report(pred, gt, 4, cfg.section("labels")["names"])
        ious.append(report["macro_iou"])
        print(f"  epoch {epoch + 1}/{epochs}  loss={np.mean(loss):.4f}  "
              f"全图 macro IoU={report['macro_iou']:.3f}")

    final_report = metrics.multiclass_report(pred, gt, 4, cfg.section("labels")["names"])
    print()
    print(metrics.format_report(final_report))

    weights = nets.save_weights(model, cfg.file("outputs", "03_tinyunet.pt"))
    viz.save_curves({"loss": losses[-min(len(losses), 60):]},
                    cfg.file("outputs", "03_loss.png"),
                    xlabel="step", ylabel="CE loss", title="训练损失")
    viz.save_curves({"macro IoU": ious}, cfg.file("outputs", "03_iou.png"),
                    xlabel="epoch", ylabel="IoU", title="从零训练：全图 macro IoU")
    rgb = raster.to_uint8_rgb(image)
    viz.save_triptych(rgb, gt, pred, cfg.file("outputs", "03_triptych.png"),
                      title="从零训练 | 影像 / 真值 / 预测")
    cfg.file("outputs", "03_result.json").write_text(
        json.dumps({"epochs": epochs, "steps_per_epoch": steps,
                    "macro_iou": final_report["macro_iou"],
                    "n_train": len(X_train)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print()
    print(f"权重      : {weights}")
    print(f"曲线      : {cfg.file('outputs', '03_iou.png')}")
    print("下一步    : labs/04_foundation/run.py —— 看同样的标注量，预训练特征能省多少")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
