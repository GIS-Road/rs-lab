"""阶段 08：一条命令串起全流程，并生成学习回顾报告。"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rs_lab import load_config  # noqa: E402

# (阶段目录, 快速模式附加参数, 是否支持 --quick)
# 只有训练类脚本接受 --quick；无差别传参会 argparse 报错并连锁中断后续阶段。
PIPELINE = [
    ("01_data", [], False),
    ("02_zero_shot", [], False),
    ("03_baseline", ["--epochs", "3"], True),
    ("04_foundation", ["--pretrain-steps", "60", "--steps", "40", "--repeats", "2"], True),
    ("05_change", [], False),
    ("06_eval", [], False),
    ("07_serve", [], False),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="训练阶段用完整步数（更慢）")
    args = parser.parse_args()
    cfg = load_config()
    cfg.ensure_dirs()

    print("=" * 66)
    print("阶段 08 | 全链路串跑")
    print("=" * 66)
    log = []
    for name, base_extra, supports_quick in PIPELINE:
        extra = [] if args.full else list(base_extra)
        if supports_quick and not args.full:
            extra.append("--quick")
        script = ROOT / "labs" / name / "run.py"
        print(f"\n>>> {name}  ({' '.join(extra) or '默认参数'})")
        proc = subprocess.run(
            [sys.executable, str(script), *extra],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        for line in output.splitlines():
            if any(k in line for k in ("=", "IoU", "F1", "标注 ", "要点", "读图", "交付",
                                       "矢量要素", "变化图斑", "最佳", "下一步")):
                print("   " + line.strip())
        status = "OK" if proc.returncode == 0 else f"FAILED({proc.returncode})"
        log.append((name, status))
        if proc.returncode != 0:
            print("   " + "\n   ".join(output.splitlines()[-12:]))
            print(f"   {name} 失败，但继续跑后续阶段以便定位问题")
        cfg.file("outputs", f"08_log_{name}.txt").write_text(output, encoding="utf-8")

    def read_json(name):
        path = cfg.file("outputs", name)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    r03, r04 = read_json("03_result.json"), read_json("04_result.json")
    r05, r06 = read_json("05_result.json"), read_json("06_report.json")

    lines = [
        "# geoai-lab 全链路报告", "",
        f"生成方式: `labs/08_capstone/run.py`  {'(完整步数)' if args.full else '(快速模式)'}",
        "", "## 阶段执行", "",
        "| 阶段 | 状态 |", "|---|---|",
    ]
    lines += [f"| {name} | {status} |" for name, status in log]
    lines += [
        "", "## 关键结果", "",
        f"- 从零训练（TinyUNet）: macro IoU = {r03.get('macro_iou', 'n/a')}，"
        f"训练块数 {r03.get('n_train', 'n/a')}",
    ]
    for row in r04.get("rows", []):
        lines.append(
            f"- 标注 {row['n_labels']} 块: 冻结特征 {row['frozen_features']:.3f} vs "
            f"从零训练 {row['from_scratch']:.3f}"
        )
    best = r06.get("best", {})
    if best:
        lines.append(
            f"- 变化检测最佳: {r06.get('best_method')} @ t={best.get('threshold')}, "
            f"F1={best.get('f1', 0):.3f}, IoU={best.get('iou', 0):.3f}"
        )
    lines += [
        "", "## 你刚跑完的链路", "",
        "1. 造带 CRS 的多波段 GeoTIFF，理解波段顺序、DN->反射率、切片",
        "2. 零样本分割（光谱指数替身 / 可插拔 SamGeo），输出 GeoJSON",
        "3. 手写 U-Net 训练循环，体会标注成本与类别不平衡",
        "4. 自监督预训练 + 冻结特征线性头，做出小样本对比曲线",
        "5. 双时相变化检测，用比值/指数压制伪变化",
        "6. 阈值扫描、混淆矩阵、误差图，识破 accuracy 陷阱",
        "7. 导出 GeoJSON / GPKG / 前端静态数据 / REST 骨架",
        "", "## 产物清单", "",
    ]
    for path in sorted(cfg.dir("outputs").glob("*")):
        if path.is_file() and not path.name.startswith("08_log_"):
            lines.append(f"- `outputs/{path.name}`")
    lines += [
        "", "## 接下来", "",
        "- 双击 `web/index.html` 看影像 + 矢量叠加，可导出 900px PNG",
        "- 读 `docs/UPSTREAM.md`，按对应顺序去看 SamGeo / TorchGeo / Prithvi 源码",
        "- 把合成影像换成真实 Sentinel-2：见 `rs_lab/catalog.stac_search_hint()`",
        "- 装 CUDA 版 torch 后，用 `--sam` / `--use-prithvi` 把真模型接进来",
    ]
    report = cfg.file("outputs", "report.md")
    report.write_text("\n".join(lines), encoding="utf-8")
    print()
    print(f"报告: {report}")
    print("预览: 双击 web/index.html")
    return 0 if all(s == "OK" for _, s in log) else 1


if __name__ == "__main__":
    raise SystemExit(main())
