"""Run the detector and the sky model over the frame index and store candidates.

This is the only expensive stage (about 1.3 s per frame on a two core laptop CPU). It
writes one parquet part per chunk, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Paths, load_image
from .detector import Box, SmokeDetector
from .features import detection_features, match_truth
from .skyline import SkySegmenter

log = logging.getLogger(__name__)


def extract_frame(img, detector: SmokeDetector, sky: SkySegmenter) -> tuple[list[dict], np.ndarray]:
    boxes = detector(img)
    skymap = sky(img)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    feats = detection_features(rgb, skymap, boxes)
    for f, b in zip(feats, boxes, strict=True):
        f.update(cx=b.cx, x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1)
    # 64 column skyline summary, kept for plots and for the sequence stage
    skyline = skymap.skyline.reshape(64, -1).mean(axis=1)
    return feats, skyline


def run_extract(index: pd.DataFrame, paths: Paths, out_dir: Path, chunk: int = 200) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = SmokeDetector(paths.yolo_onnx)
    sky = SkySegmenter(paths.sky_param, paths.sky_bin)
    for start in range(0, len(index), chunk):
        part = out_dir / f"candidates-{start:06d}.parquet"
        if part.exists():
            continue
        t0 = time.time()
        rows = []
        for rec in index.iloc[start : start + chunk].itertuples():
            try:
                img = load_image(rec.path)
            except Exception as exc:  # corrupt file: record it, do not stop the run
                log.warning("skipping unreadable frame %s: %s", rec.frame_id, exc)
                continue
            feats, skyline = extract_frame(img, detector, sky)
            if not feats:
                rows.append(dict(frame_id=rec.frame_id, det=-1, skyline=skyline.tolist()))
            for k, f in enumerate(feats):
                b = Box(f["cx"], f["cy"], f["w"], f["h"], f["conf"])
                rows.append(
                    dict(
                        frame_id=rec.frame_id,
                        det=k,
                        is_smoke=match_truth(b, rec.boxes),
                        skyline=skyline.tolist() if k == 0 else None,
                        **f,
                    )
                )
        pd.DataFrame(rows).to_parquet(part, index=False)
        log.info("chunk %d: %d frames in %.0fs", start, min(chunk, len(index) - start), time.time() - t0)
    return load_candidates(out_dir)


def load_candidates(out_dir: Path) -> pd.DataFrame:
    parts = sorted(Path(out_dir).glob("candidates-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no candidate parts in {out_dir}; run `cerro-watch extract` first")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
