"""Per detection features: what the detector said, where the box sits against the skyline,
and how the pixels inside the box compare with the ring of pixels around it.

Everything here is cheap numpy on the frame that is already in memory, so it runs on the
same small computer that runs the detector.
"""

from __future__ import annotations

import numpy as np

from .detector import Box
from .skyline import SkyMap

FEATURES = [
    "conf",
    "w",
    "h",
    "area",
    "aspect",
    "cy",
    "sky_in_box",
    "bottom_vs_skyline",
    "top_vs_skyline",
    "image_sky_fraction",
    "sat_in",
    "sat_delta",
    "val_delta",
    "blue_excess_delta",
    "texture_in",
    "texture_ratio",
    "edge_ratio",
    "n_dets",
    "rank",
]


def _crop(arr: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    h, w = arr.shape[:2]
    a, b = int(np.clip(x0 * w, 0, w - 1)), int(np.clip(np.ceil(x1 * w), 1, w))
    c, d = int(np.clip(y0 * h, 0, h - 1)), int(np.clip(np.ceil(y1 * h), 1, h))
    return arr[c : max(d, c + 1), a : max(b, a + 1)]


def _ring_mask(shape: tuple[int, int], box: Box, grow: float = 1.0) -> tuple[slice, slice, np.ndarray]:
    """Slices of the grown box and a mask that is True outside the inner box."""
    h, w = shape
    gx, gy = box.w * grow, box.h * grow
    x0, x1 = max(0.0, box.x0 - gx), min(1.0, box.x1 + gx)
    y0, y1 = max(0.0, box.y0 - gy), min(1.0, box.y1 + gy)
    xs = slice(int(x0 * w), max(int(np.ceil(x1 * w)), int(x0 * w) + 1))
    ys = slice(int(y0 * h), max(int(np.ceil(y1 * h)), int(y0 * h) + 1))
    mask = np.ones((ys.stop - ys.start, xs.stop - xs.start), dtype=bool)
    ix0 = int(box.x0 * w) - xs.start
    ix1 = int(np.ceil(box.x1 * w)) - xs.start
    iy0 = int(box.y0 * h) - ys.start
    iy1 = int(np.ceil(box.y1 * h)) - ys.start
    mask[max(iy0, 0) : max(iy1, 0), max(ix0, 0) : max(ix1, 0)] = False
    return ys, xs, mask


def _hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return sat, mx


def _grad(gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    return np.hypot(gx, gy)


def skyline_under_box(sky: SkyMap, box: Box) -> float:
    n = sky.skyline.size
    a = int(np.clip(box.x0 * n, 0, n - 1))
    b = int(np.clip(np.ceil(box.x1 * n), a + 1, n))
    return float(np.median(sky.skyline[a:b]))


def detection_features(rgb: np.ndarray, sky: SkyMap, boxes: list[Box]) -> list[dict]:
    """rgb is float32 HxWx3 in 0..1. Returns one feature dict per box, same order."""
    sat, val = _hsv(rgb)
    gray = rgb.mean(axis=-1)
    grad = _grad(gray)
    blue_excess = rgb[..., 2] - (rgb[..., 0] + rgb[..., 1]) / 2
    sky_bin = sky.prob > 0.5
    out = []
    order = np.argsort([-b.conf for b in boxes])
    rank = {int(i): r for r, i in enumerate(order)}
    for i, b in enumerate(boxes):
        sl = skyline_under_box(sky, b)
        ys, xs, ring = _ring_mask(gray.shape, b)
        inner = ~ring

        def stats(a: np.ndarray, ys=ys, xs=xs, inner=inner, ring=ring) -> tuple[float, float]:
            win = a[ys, xs]
            vin = float(win[inner].mean()) if inner.any() else 0.0
            vout = float(win[ring].mean()) if ring.any() else vin
            return vin, vout

        s_in, s_out = stats(sat)
        v_in, v_out = stats(val)
        be_in, be_out = stats(blue_excess)
        g_in, g_out = stats(grad)
        win = gray[ys, xs]
        t_in = float(win[inner].std()) if inner.any() else 0.0
        t_out = float(win[ring].std()) if ring.any() else t_in
        sky_box = _crop(sky_bin, b.x0, b.y0, b.x1, b.y1)
        out.append(
            dict(
                conf=b.conf,
                w=b.w,
                h=b.h,
                area=b.w * b.h,
                aspect=b.h / max(b.w, 1e-6),
                cy=b.cy,
                sky_in_box=float(sky_box.mean()) if sky_box.size else 0.0,
                bottom_vs_skyline=b.y1 - sl,
                top_vs_skyline=b.y0 - sl,
                image_sky_fraction=sky.sky_fraction,
                sat_in=s_in,
                sat_delta=s_in - s_out,
                val_delta=v_in - v_out,
                blue_excess_delta=be_in - be_out,
                texture_in=t_in,
                texture_ratio=t_in / (t_out + 1e-3),
                edge_ratio=g_in / (g_out + 1e-3),
                n_dets=len(boxes),
                rank=rank[i],
            )
        )
    return out


def match_truth(box: Box, truth: list[tuple[float, float, float, float]], min_iou: float = 0.1) -> bool:
    """A detection is true smoke if it overlaps a labeled plume or its center falls inside one.

    Plume boxes are drawn loosely by annotators, so a strict IoU of 0.5 would call many
    correct detections false. The center rule keeps a tight box inside a wide label.
    """
    from .detector import iou

    for cx, cy, w, h in truth:
        t = Box(cx, cy, w, h, 1.0)
        if iou(box, t) >= min_iou:
            return True
        if t.x0 <= box.cx <= t.x1 and t.y0 <= box.cy <= t.y1:
            return True
    return False
