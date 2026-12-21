"""Live mode: score frames of one camera in time order and emit alerts.

This is what would run next to a ridge camera or in the fire service's control room.
Frames are read in file name order (Pyronear style names carry the timestamp).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from .alerts import alert_text, load_cameras
from .data import Paths, load_image
from .detector import SmokeDetector
from .extract import extract_frame
from .features import FEATURES
from .sequences import link_tracks

log = logging.getLogger(__name__)


def watch_folder(
    frames_dir: Path,
    camera_id: str,
    cameras: Path,
    model_path: Path | None,
    threshold: float,
    min_hits: int,
    paths: Paths,
) -> Iterator[str]:
    """Yield one Spanish alert per plume track that reaches `min_hits` frames.

    By default the detector score is used directly (the setting that held up in the
    region held out evaluation). Passing a re-scorer model switches on the experimental
    skyline and appearance re-scorer.
    """
    cams = load_cameras(cameras)
    if camera_id not in cams:
        raise KeyError(f"camera {camera_id!r} not in {cameras}")
    cam = cams[camera_id]
    detector = SmokeDetector(paths.yolo_onnx)
    booster = sky = None
    if model_path is not None:
        import lightgbm as lgb

        from .skyline import SkySegmenter

        booster = lgb.Booster(model_file=str(model_path))
        sky = SkySegmenter(paths.sky_param, paths.sky_bin)
    files = sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise FileNotFoundError(f"no frames in {frames_dir}")
    per_frame: list[list[tuple]] = []
    alerted: set[int] = set()
    for f in files:
        img = load_image(str(f))
        if booster is None:
            boxes = detector(img)
            rows = [dict(x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1, cx=b.cx, conf=b.conf) for b in boxes]
            scores = [b.conf for b in boxes]
        else:
            rows, _ = extract_frame(img, detector, sky)
            scores = booster.predict(pd.DataFrame(rows)[FEATURES].to_numpy(dtype=np.float32)) if rows else []
        kept = [
            (r["x0"], r["y0"], r["x1"], r["y1"], False, float(s), r["cx"])
            for r, s in zip(rows, scores, strict=True)
            if s >= threshold
        ]
        per_frame.append(kept)
        tracks = link_tracks([[k[:5] for k in fr] for fr in per_frame])
        for i, t in enumerate(tracks):
            if len(t.frames) >= min_hits and i not in alerted and t.frames[-1] == len(per_frame) - 1:
                alerted.add(i)
                match = next(k for k in per_frame[-1] if tuple(k[:4]) == t.last)
                yield alert_text(cam, match[6], match[5], len(t.frames), f.stem)
        log.info("%s: %d candidates above threshold", f.name, len(kept))
