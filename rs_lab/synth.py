"""可复现的合成遥感场景。

为什么不直接下载真实影像：学习阶段要的是「可控、可复现、无需网络、
且能精确知道真值」的数据。等流程跑通，再用 STAC 换真实影像
（见 rs_lab/catalog.stac_search_hint）。

数据是 6 波段 uint16 DN（scale=1e-4 -> 反射率），带 CRS 与仿射变换，
每类地物有刻意设计的光谱特征，使 NDWI / NDBI 真的能分出水体和建筑。
"""
from __future__ import annotations

import numpy as np

# 顺序与 configs/lab.yaml 的 scene_order 一致
SPECTRA_DN = {
    0: np.array([900, 1100, 1400, 1900, 2600, 2300], dtype=np.float32),   # 裸土/背景
    1: np.array([1500, 1600, 1700, 1500, 3200, 3000], dtype=np.float32),   # 建筑：SWIR 高
    2: np.array([1100, 1500, 900, 300, 200, 180], dtype=np.float32),       # 水体：GREEN 高、NIR 低
    3: np.array([500, 700, 500, 4200, 1500, 900], dtype=np.float32),       # 植被：NIR 高
}

# 类内混淆变体：真实遥感里「建筑 vs 硬化裸地」是最经典的难分组合。
# 加进它们是故意让 02 的规则分割拿不到满分 —— 否则学习者会误以为
# 三个指数阈值就够了，03/04 的训练环节就失去意义。
CONFUSE_DN = {
    0: np.array([1400, 1500, 1600, 1450, 2900, 2700], dtype=np.float32),  # 水泥硬化地面，NDBI 像建筑
    1: np.array([1000, 1150, 1300, 1750, 2100, 1950], dtype=np.float32),  # 深色屋顶，NDBI 像裸土
}


def _base_mask(height, width, rng):
    """生成 t1 的地物布局，返回 (mask, 已占用建筑格列表, 网格参数)。"""
    mask = np.zeros((height, width), dtype=np.uint8)

    # 植被斑块：随机圆叠加，形成不规则形状
    for _ in range(22):
        cy = int(rng.integers(0, height))
        cx = int(rng.integers(0, width))
        radius = int(rng.integers(18, 55))
        yy, xx = np.ogrid[:height, :width]
        circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        mask[circle] = 3

    # 水体：两个椭圆
    for cy, cx, ry, rx in [(140, 390, 46, 72), (400, 105, 34, 52)]:
        yy, xx = np.ogrid[:height, :width]
        ellipse = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
        mask[ellipse] = 2

    # 建筑：规则网格里随机放置矩形（便于后续找空格新增）
    grid = 6
    cell = height // grid
    occupied = []
    for gy in range(grid):
        for gx in range(grid):
            if rng.random() < 0.42:
                continue
            pad = int(rng.integers(8, 16))
            x0, y0 = gx * cell + pad, gy * cell + pad
            x1, y1 = (gx + 1) * cell - pad, (gy + 1) * cell - pad
            mask[y0:y1, x0:x1] = 1
            occupied.append((gy, gx, x0, y0, x1, y1))

    # 类内光谱混淆场：标签不变，只让光谱「看起来像别的类」
    mix = np.zeros((height, width), dtype=np.uint8)
    mix[(mask == 1) & (rng.random((height, width)) < 0.30)] = 1
    for _ in range(6):
        cy = int(rng.integers(0, height))
        cx = int(rng.integers(0, width))
        radius = int(rng.integers(12, 34))
        yy, xx = np.ogrid[:height, :width]
        patch = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
        mix[(mask == 0) & patch] = 1
    return mask, occupied, (grid, cell), mix


def _extra_buildings(rng, occupied, grid_info):
    """t2 新增的建筑：只放在 t1 没占用的格子里，保证变化真值干净。"""
    grid, cell = grid_info
    used = {(gy, gx) for gy, gx, *_ in occupied}
    free = [(gy, gx) for gy in range(grid) for gx in range(grid) if (gy, gx) not in used]
    rng.shuffle(free)
    additions = []
    for gy, gx in free[:4]:
        pad = int(rng.integers(8, 16))
        additions.append((
            gx * cell + pad, gy * cell + pad,
            (gx + 1) * cell - pad, (gy + 1) * cell - pad,
        ))
    return additions


def _render(mask, mix, rng, variant, height, width):
    """按类别光谱渲染多波段影像，并叠加渐变光照与传感器噪声。"""
    n_bands = len(SPECTRA_DN[0])
    image = np.zeros((n_bands, height, width), dtype=np.float32)
    for value, spectrum in SPECTRA_DN.items():
        normal = (mask == value) & (mix == 0)
        confuse = (mask == value) & (mix == 1)
        alt = CONFUSE_DN.get(value, spectrum)
        for band in range(n_bands):
            image[band][normal] = spectrum[band]
            image[band][confuse] = alt[band]

    # 渐变光照：t1 与 t2 略有不同 —— 这正是「伪变化」的来源
    yy, xx = np.mgrid[:height, :width]
    if variant == "t2":
        illum = 0.94 + 0.16 * (xx / width) + 0.03 * (yy / height)
        # 局部光照异常：模拟云影 / 不同时相太阳角造成的增益差。
        # 这块区域地物根本没变，但像素差会很大 —— 05 要抓的「伪变化」就来自这里。
        anomaly = np.zeros((height, width), dtype=np.float32)
        anomaly[70:210, 300:470] = 1.0
        illum = illum * (1.0 - 0.45 * anomaly)
    else:
        illum = 0.90 + 0.15 * (xx / width)
    image *= illum[np.newaxis, ...]

    # 传感器噪声（DN 量级）
    image += rng.normal(0, 45, size=image.shape).astype(np.float32)
    return np.clip(image, 0, 10000).astype(np.uint16)


def build_scene(cfg, variant="t1", seed=None):
    """返回 (image uint16 (6,H,W), mask uint8 (H,W))。"""
    scene = cfg.section("scene")
    height, width = int(scene["height"]), int(scene["width"])
    rng = np.random.default_rng(int(seed if seed is not None else cfg["seed"]))
    mask, occupied, grid_info, mix = _base_mask(height, width, rng)
    if variant == "t2":
        for x0, y0, x1, y1 in _extra_buildings(rng, occupied, grid_info):
            mask[y0:y1, x0:x1] = 1
            # 少数新增建筑用深色屋顶，让变化检测出现真实漏检
            if rng.random() < 0.25:
                mix[y0:y1, x0:x1] = 1
    image = _render(mask, mix, rng, variant, height, width)
    return image, mask


def change_ground_truth(mask_t1, mask_t2):
    """新增建筑为变化（1），其余为背景（0）。光照差异不进真值。"""
    return (((mask_t2 == 1) & (mask_t1 != 1))).astype(np.uint8)
