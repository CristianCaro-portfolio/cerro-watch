"""Skyline from a small sky segmentation network (U2-Netp, ncnn fp16, mirrored by Pyronear).

A wildfire plume starts on the ground and rises. Clouds, fog banks and sun glare that
fool smoke detectors usually sit in the sky. Knowing where the skyline is in each frame
gives the re-scorer a physical cue the detector does not have.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SKY_INPUT = 384


@dataclass
class SkyMap:
    """Sky probability on a SKY_INPUT x SKY_INPUT grid plus a per-column skyline."""

    prob: np.ndarray  # (H, W) float32 in 0..1
    skyline: np.ndarray  # (W,) normalized row (0 top, 1 bottom) where terrain starts

    @property
    def sky_fraction(self) -> float:
        return float((self.prob > 0.5).mean())


def skyline_from_prob(prob: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Row where terrain starts in each column.

    Scans from the top and stops at the first non sky pixel. A column that is all sky
    returns 1.0, a column with no sky at all returns 0.0. A running median over columns
    removes single column spikes from trees and antennas.
    """
    h, w = prob.shape
    sky = prob > thr
    nonsky = ~sky
    first = np.where(nonsky.any(axis=0), nonsky.argmax(axis=0), h)
    rows = first.astype(np.float32) / h
    k = max(3, w // 48) | 1
    padded = np.pad(rows, k // 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=1).astype(np.float32)


class SkySegmenter:
    def __init__(self, param_path: Path, bin_path: Path, threads: int = 2):
        import ncnn

        for p in (param_path, bin_path):
            if not Path(p).exists():
                raise FileNotFoundError(f"sky model not found: {p}. Run `cerro-watch fetch` first.")
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.load_param(str(param_path))
        self.net.load_model(str(bin_path))

    def __call__(self, img: Image.Image) -> SkyMap:
        import ncnn

        arr = np.asarray(img.convert("RGB").resize((SKY_INPUT, SKY_INPUT), Image.BILINEAR), dtype=np.float32)
        arr = np.ascontiguousarray(arr.transpose(2, 0, 1) / 255.0)
        ex = self.net.create_extractor()
        ex.input("input.1", ncnn.Mat(arr))
        _, out = ex.extract("1959")
        prob = np.array(out, dtype=np.float32).reshape(SKY_INPUT, SKY_INPUT)
        # min-max normalisation as in the reference post-processing
        lo, hi = float(prob.min()), float(prob.max())
        prob = (prob - lo) / (hi - lo) if hi - lo > 1e-6 else np.zeros_like(prob)
        return SkyMap(prob=prob, skyline=skyline_from_prob(prob))
