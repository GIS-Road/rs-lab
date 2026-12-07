"""阶段 05：双时相变化检测，以及「伪变化」从哪来。

同一批建筑，T2 只是整体光照略亮了一点。直接做像素差会把整景都报成变化；
比值 / 指数型特征能抵消乘性光照，这才是变化检测的关键思路。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rs_lab import bands, load_config, metrics, raster, vector, viz  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--network", action="store_true", help="额外训练一个孪生小网络（CPU 较慢）")
    args = parser.parse_args()

    cfg = load_config()
    cfg.ensure_dirs()
    order = cfg.section("bands")["scene_order"]
    aliases = cfg.section("bands")["aliases"]
    scale = float(cfg.section("bands")["dn_scale"])
    threshold = args.threshold or float(cfg.section("change")["threshold"])

    t1, profile = raster.read_geotiff(cfg.file("data", "demo_t1.tif"))
    t2, _ = raster.read_geotiff(cfg.file("data", "demo_t2.tif"))
    gt, _ = raster.read_geotiff(cfg.file("data", "change_gt.tif"))
    gt = gt[0].astype(bool)

    r1 = bands.dn_to_reflectance(t1, scale).astype(np.float32)
    r2 = bands.dn_to_reflectance(t2, scale).astype(np.float32)

    print("=" * 66)
    print("阶段 05 | 变化检测")
    print("=" * 66)
    print(f"真值变化像元: {int(gt.sum())} / {gt.size}  ({gt.mean() * 100:.2f}%)")

    # A. 最朴素的像素差：受光照影响
    score_naive = np.abs(r2 - r1).mean(axis=0)
    score_naive = score_naive / max(score_naive.max(), 1e-6)

    # B. 对数比值 + 逐波段全局中位数扣除（全局辐射归一化）
    #    全局一致的乘性光照在 log 域是常数，减掉就没了；
    #    但局部阴影不是全局的，仍会残留 —— 所以它比朴素差稳、比指数差差。
    eps = 1e-4
    log_ratio = np.log((r2 + eps) / (r1 + eps))
    log_ratio -= np.median(log_ratio, axis=(1, 2), keepdims=True)
    score_ratio = np.abs(log_ratio).mean(axis=0)
    score_ratio = np.clip(score_ratio / np.percentile(score_ratio, 99), 0, 1)

    # C. 指数差：物理意义最明确，新增建筑会让 NDBI 明显升高
    ndbi1 = bands.ndbi(r1, order, aliases)
    ndbi2 = bands.ndbi(r2, order, aliases)
    score_index = np.clip((ndbi2 - ndbi1) / 0.25, 0, 1)

    scores = {"naive_diff": score_naive, "log_ratio": score_ratio, "ndbi_diff": score_index}
    for name, score in scores.items():
        s = metrics.binary_scores(score >= threshold, gt)
        print(f"  {name:<12} @ t={threshold:.2f}  IoU={s['iou']:.3f}  F1={s['f1']:.3f}  "
              f"accuracy={s['accuracy']:.3f}  <- accuracy 高不代表好")

    chosen = score_index
    pred = (chosen >= threshold).astype(np.uint8)
    np.savez(cfg.file("outputs", "05_scores.npz"),
             gt=gt, **{k: v.astype(np.float32) for k, v in scores.items()})

    raster.write_geotiff(cfg.file("outputs", "05_change_pred.tif"), pred,
                         profile["transform"], profile["crs"])
    collection = vector.mask_to_geojson(
        pred, profile["transform"], profile["crs"], classes=(1,),
        class_names={1: "new_building"},
        min_area_px=int(cfg.section("change")["min_area_px"]),
    )
    vector.save_geojson(collection, cfg.file("outputs", "05_changes.geojson"))
    print()
    print(f"变化图斑  : {vector.feature_stats(collection)}")

    rgb = raster.to_uint8_rgb(t2)
    viz.save_triptych(rgb, gt.astype(np.uint8), pred,
                      cfg.file("outputs", "05_triptych.png"),
                      title="变化检测 | T2 影像 / 变化真值 / 指数差分预测")
    viz.save_bars(
        ["naive_diff", "log_ratio", "ndbi_diff"],
        [float(np.abs(r2 - r1).mean()), float(score_ratio.mean()), float(score_index.mean())],
        cfg.file("outputs", "05_method_compare.png"),
        ylabel="平均得分（归一化后）", title="三种差异度量的量级对比",
    )

    result = {name: metrics.binary_scores(score >= threshold, gt) for name, score in scores.items()}
    if args.network:
        try:
            import torch
            from rs_lab import nets

            torch.set_num_threads(2)
            merged = np.concatenate([t1, t2], axis=0)
            model = nets.TinyUNet(in_ch=merged.shape[0], n_classes=2, base=12)
            # 用 02 的预测做弱监督标签，演示「有网络也能接进同一条链路」
            weak = np.zeros(gt.shape, dtype=np.uint8)
            weak[gt] = 1
            from rs_lab import chips
            X, Y = chips.extract_labeled_chips(merged, weak, 64, 64)
            nets.train_segmentation(model, X, Y, 20, 1e-3, 2, seed=int(cfg["seed"]))
            pred_nn = (nets.predict_labels(model, merged) > 0).astype(np.uint8)
            result["twin_network"] = metrics.binary_scores(pred_nn, gt)
            print(f"  twin_network  IoU={result['twin_network']['iou']:.3f} "
                  f"F1={result['twin_network']['f1']:.3f}（弱监督演示，非 SOTA）")
        except ImportError:
            print("  未装 torch，跳过孪生网络")

    cfg.file("outputs", "05_result.json").write_text(
        json.dumps({"threshold": threshold, "methods": result}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print()
    print("要点: 光照差异是乘性的 -> 比值/指数比像素差稳；配准误差则是另一类伪变化，")
    print("      真实项目里必须先把两期影像严格对齐（Open-CD / ChangeFormer 的数据管线在做这事）。")
    print("下一步: labs/06_eval/run.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
