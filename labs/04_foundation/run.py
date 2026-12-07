"""阶段 04：预训练特征为什么能省标注 —— 本项目的核心实验。

不需要下载 Prithvi 权重，也能在本地 CPU 上复现「基础模型」的核心逻辑：
  1) 自监督预训练（预测 NDWI/NDBI/NDVI 物理指数，零人工标注）
  2) 冻结编码器 + 轻量线性头（只训 head）
  3) 与「同样标注量、从零训练」正面对比

跑完你会看到一条曲线：标注越少，预训练优势越大；标注多了差距收窄。
真模型的接法写在 README，装了 terratorch 后可以换真权重复跑。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rs_lab import chips, load_config, metrics, raster, viz  # noqa: E402


def evaluate(model, image, gt, cfg):
    from rs_lab import nets

    pred = nets.predict_labels(model, image)
    report = metrics.multiclass_report(pred, gt, 4, cfg.section("labels")["names"])
    return round(report["macro_iou"], 4), pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-steps", type=int, default=80)
    parser.add_argument("--steps", type=int, default=50, help="每个样本量下训练步数")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--repeats", type=int, default=3,
                        help="每个配置重复几次取均值（小样本单次实验方差极大）")
    parser.add_argument("--use-prithvi", action="store_true",
                        help="若已装 terratorch，用真权重替换本地编码器（需 GPU/权重）")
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
    image, _ = raster.read_geotiff(cfg.file("data", "demo_t1.tif"))
    gt, _ = raster.read_geotiff(cfg.file("data", "demo_mask_t1.tif"))
    gt = gt[0]
    X, Y = chips.extract_labeled_chips(image, gt, int(m["chip_size"]), int(m["stride"]))
    rng = np.random.default_rng(int(cfg["seed"]))
    perm = rng.permutation(len(X))
    X, Y = X[perm], Y[perm]

    steps = max(8, args.steps // 2) if args.quick else int(args.steps)
    pre_steps = max(10, args.pretrain_steps // 2) if args.quick else int(args.pretrain_steps)
    sample_sizes = [4, 16, 64]

    print("=" * 66)
    print("阶段 04 | 冻结特征 vs 从零训练")
    print("=" * 66)
    print(f"可用标注块: {len(X)}   对比样本量: {sample_sizes}")
    print(f"每配置训练: {steps} 步   自监督预训练: {pre_steps} 步（零标注）")

    if args.use_prithvi:
        try:
            import terratorch  # noqa: F401
            print("已检测到 terratorch。真权重接法见本目录 README；"
                  "本次仍用本地编码器保证 CPU 可复现。")
        except ImportError:
            print("未装 terratorch，继续使用本地自监督编码器。")

    # 自监督目标：从影像直接算出的物理指数，无需任何人工标注
    from rs_lab import bands

    order = cfg.section("bands")["scene_order"]
    aliases = cfg.section("bands")["aliases"]
    refl = bands.dn_to_reflectance(image, float(cfg.section("bands")["dn_scale"]))
    indices = np.stack([
        bands.ndwi(refl, order, aliases),
        bands.ndbi(refl, order, aliases),
        bands.index(refl, order, "NIR", "RED", aliases),
    ]).astype(np.float32)
    targets = np.clip((indices + 1.0) / 2.0, 0, 1)

    encoder = nets.TinyUNet(in_ch=image.shape[0], n_classes=4, base=16)
    recon_loss = nets.pretrain_encoder(
        encoder, image, pre_steps, targets, seed=int(cfg["seed"])
    )
    print(f"自监督预训练完成，指数预测 loss {recon_loss[0]:.4f} -> {recon_loss[-1]:.4f}")
    print("  说明: 两边训练步数相同；线性头只训一个 1x1 卷积，收敛更快，故用更大的 lr")

    probe_lr = float(m.get("probe_lr", 0.01))
    repeats = max(1, int(args.repeats))
    print(f"重复实验  : 每个配置 {repeats} 次取均值（小样本单次结果方差极大）")

    rows = []
    pred_probe = None
    for n in sample_sizes:
        n = min(n, len(X))
        probe_scores, scratch_scores = [], []
        for rep in range(repeats):
            seed = int(cfg["seed"]) + rep * 17
            probe = nets.LinearProbe(copy.deepcopy(encoder), encoder.base * 2, 4, freeze=True)
            nets.train_segmentation(probe, X[:n], Y[:n], steps, probe_lr, 4, seed=seed)
            iou_probe, pred = evaluate(probe, image, gt, cfg)
            probe_scores.append(iou_probe)
            if pred_probe is None:
                pred_probe = pred

            scratch = nets.TinyUNet(in_ch=image.shape[0], n_classes=4, base=16)
            nets.train_segmentation(scratch, X[:n], Y[:n], steps, float(m["lr"]), 4, seed=seed)
            iou_scratch, _ = evaluate(scratch, image, gt, cfg)
            scratch_scores.append(iou_scratch)

        mean_probe, mean_scratch = float(np.mean(probe_scores)), float(np.mean(scratch_scores))
        rows.append({
            "n_labels": n,
            "frozen_features": round(mean_probe, 4),
            "from_scratch": round(mean_scratch, 4),
            "probe_std": round(float(np.std(probe_scores)), 4),
            "scratch_std": round(float(np.std(scratch_scores)), 4),
        })
        print(f"  标注 {n:>3} 块 | 冻结特征 {mean_probe:.3f}±{np.std(probe_scores):.3f} "
              f"| 从零训练 {mean_scratch:.3f}±{np.std(scratch_scores):.3f} "
              f"| 差值 {mean_probe - mean_scratch:+.3f}")

    viz.save_curves(
        {"冻结特征 + 线性头": [r["frozen_features"] for r in rows],
         "从零训练": [r["from_scratch"] for r in rows]},
        cfg.file("outputs", "04_few_shot.png"),
        xlabel="标注样本量（块）", ylabel="全图 macro IoU",
        title="小样本对比：预训练特征的价值",
        x_values=[r["n_labels"] for r in rows],
    )
    rgb = raster.to_uint8_rgb(image)
    viz.save_triptych(rgb, gt, pred_probe, cfg.file("outputs", "04_triptych.png"),
                      title="冻结特征 + 轻量头 | 最少标注下的预测")
    cfg.file("outputs", "04_result.json").write_text(
        json.dumps({"note": "本地 CPU 可复现实验，非 Prithvi 真实权重",
                    "pretrain_steps": pre_steps, "steps": steps,
                    "repeats": repeats, "rows": rows},
                   ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print()
    print("读图要点:")
    print("  1) 标注极少时，冻结特征已能分出地物，从零训练基本在瞎猜。")
    print("  2) 训练预算固定时，从零训练几十步内几乎不收敛；给足步数差距才会收窄，")
    print("     代价是算力 —— 预训练买的是「标注成本 + 收敛速度」，不是精度上限。")
    print("  3) 真 Prithvi/Clay 的差别只有规模和预训练数据，范式完全一致。")
    print("  4) 每个点重复多次取均值 —— 小样本单次实验的方差足以让结论反过来。")
    print(f"对比曲线  : {cfg.file('outputs', '04_few_shot.png')}")
    print("下一步    : labs/05_change/run.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
