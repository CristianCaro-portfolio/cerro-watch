"""Sequence level alerting: a plume persists and grows, a passing cloud or a glare spot
usually does not.

Frames from the same camera are grouped into sequences (a new sequence starts after a
gap of more than `max_gap_min` minutes). Candidates above threshold are linked across
consecutive frames into tracks by box overlap or center distance. An alert fires when a
track has been seen in `min_hits` frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def assign_sequences(frames: pd.DataFrame, max_gap_min: float = 30.0) -> pd.Series:
    """Return a sequence id per frame. `frames` needs camera and ts columns."""
    f = frames.sort_values(["camera", "ts"])
    gap = f.groupby("camera")["ts"].diff().dt.total_seconds().div(60)
    new = gap.isna() | (gap > max_gap_min)
    seq = new.cumsum().astype(int)
    return seq.reindex(frames.index)


@dataclass
class Track:
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)  # x0 y0 x1 y1
    frames: list[int] = field(default_factory=list)
    smoke: list[bool] = field(default_factory=list)

    @property
    def last(self) -> tuple[float, float, float, float]:
        return self.boxes[-1]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return min(1.0, inter / union) if union > 0 else 0.0


def _close(a, b, max_center_dist: float) -> bool:
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return _iou(a, b) > 0.05 or np.hypot(ca[0] - cb[0], ca[1] - cb[1]) < max_center_dist


def link_tracks(per_frame: list[list[tuple]], max_center_dist: float = 0.08, max_skip: int = 1) -> list[Track]:
    """Greedy linking. per_frame[i] is a list of (x0, y0, x1, y1, is_smoke) above threshold."""
    tracks: list[Track] = []
    for i, dets in enumerate(per_frame):
        used: set[int] = set()
        for d in dets:
            box = tuple(d[:4])
            best, best_j = None, -1
            for j, t in enumerate(tracks):
                if j in used or i - t.frames[-1] > max_skip + 1:
                    continue
                if _close(t.last, box, max_center_dist):
                    best, best_j = t, j
                    break
            if best is None:
                tracks.append(Track([box], [i], [bool(d[4])]))
                used.add(len(tracks) - 1)
            else:
                best.boxes.append(box)
                best.frames.append(i)
                best.smoke.append(bool(d[4]))
                used.add(best_j)
    return tracks


def sequence_alerts(
    cands: pd.DataFrame,
    frames: pd.DataFrame,
    score_col: str,
    threshold: float,
    min_hits: int,
) -> pd.DataFrame:
    """One row per sequence: did it alert, on which frame, and was the alerting track smoke."""
    c = cands[(cands["det"] >= 0) & (cands[score_col] >= threshold)]
    by_frame = {fid: g for fid, g in c.groupby("frame_id")}
    rows = []
    for seq_id, g in frames.sort_values("ts").groupby("seq"):
        ids = list(g.index)
        per_frame = []
        for fid in ids:
            d = by_frame.get(fid)
            per_frame.append(
                [] if d is None else list(zip(d["x0"], d["y0"], d["x1"], d["y1"], d["is_smoke"], strict=True))
            )
        tracks = link_tracks(per_frame)
        first_true = first_false = None
        for t in tracks:
            if len(t.frames) < min_hits:
                continue
            fire_at = t.frames[min_hits - 1]
            is_true = sum(t.smoke) * 2 >= len(t.smoke)
            if is_true:
                first_true = fire_at if first_true is None else min(first_true, fire_at)
            else:
                first_false = fire_at if first_false is None else min(first_false, fire_at)
        smoke_flags = g["has_smoke"].to_numpy()
        first_smoke = int(np.argmax(smoke_flags)) if smoke_flags.any() else None
        rows.append(
            dict(
                seq=seq_id,
                camera=g["camera"].iloc[0],
                region=g["region"].iloc[0],
                n_frames=len(ids),
                has_smoke=bool(smoke_flags.any()),
                alert_true=first_true is not None,
                alert_false=first_false is not None,
                frames_to_alert=(first_true - first_smoke)
                if (first_true is not None and first_smoke is not None)
                else None,
            )
        )
    return pd.DataFrame(rows)
