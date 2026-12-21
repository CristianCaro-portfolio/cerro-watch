"""Turn a score into an alarm threshold that respects the false alarm budget an operator sets.

An operator watching ten ridge cameras can only check so many false alarms per shift.
Instead of a fixed threshold, the operator states the budget (for example: at most 5
percent of frames without smoke may raise an alarm) and the threshold is picked on
calibration data so that a one sided Clopper-Pearson upper bound of the false alarm
rate stays under that budget. With few calibration frames the bound is wide and the
threshold gets stricter on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.1) -> float:
    """One sided (1 - alpha) upper bound on a binomial rate with k events in n trials."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1 - alpha, k + 1, n - k))


def frame_table(cands: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Per frame: best smoke score and best false score.

    A frame raises a false alarm at threshold t if any non smoke candidate scores >= t.
    A smoke frame is caught at t if any true smoke candidate scores >= t.
    """
    c = cands[cands["det"] >= 0]
    smoke = c["is_smoke"].fillna(False).astype(bool)
    best_true = c[smoke].groupby("frame_id")[score_col].max()
    best_false = c[~smoke].groupby("frame_id")[score_col].max()
    frames = pd.DataFrame({"frame_id": cands["frame_id"].unique()}).set_index("frame_id")
    frames["best_true"] = best_true
    frames["best_false"] = best_false
    return frames.fillna(-np.inf)


@dataclass
class OperatingPoint:
    threshold: float
    false_alarm_rate: float
    false_alarm_upper: float
    recall: float
    n_frames: int
    n_smoke_frames: int


def operating_point(frames: pd.DataFrame, has_smoke: pd.Series, t: float, alpha: float = 0.1) -> OperatingPoint:
    fa = np.isfinite(frames["best_false"]) & (frames["best_false"] >= t)
    smoke = has_smoke.reindex(frames.index).fillna(False).astype(bool)
    bt = frames.loc[smoke, "best_true"]
    caught = np.isfinite(bt) & (bt >= t)
    k, n = int(fa.sum()), len(frames)
    return OperatingPoint(
        threshold=float(t),
        false_alarm_rate=k / n if n else 0.0,
        false_alarm_upper=clopper_pearson_upper(k, n, alpha),
        recall=float(caught.mean()) if len(caught) else float("nan"),
        n_frames=n,
        n_smoke_frames=int(smoke.sum()),
    )


def threshold_for_budget(frames: pd.DataFrame, budget: float, alpha: float = 0.1) -> float:
    """Lowest threshold whose upper bound on the per frame false alarm rate is <= budget."""
    false_scores = frames["best_false"].to_numpy()
    n = len(false_scores)
    finite = false_scores[np.isfinite(false_scores)]
    # just above each false score, so that score itself no longer fires
    candidates = np.unique(np.concatenate([np.nextafter(finite, np.inf), [1.0 + 1e-9]]))
    for t in np.sort(candidates):
        k = int((np.isfinite(false_scores) & (false_scores >= t)).sum())
        if clopper_pearson_upper(k, n, alpha) <= budget:
            return float(t)
    return float("inf")


def recall_at_rate(frames: pd.DataFrame, has_smoke: pd.Series, rate: float) -> tuple[float, float]:
    """Recall at the threshold whose empirical false alarm rate is closest below `rate`.

    Used to compare two scores at the same false alarm rate on the same frames.
    """
    false_scores = np.sort(frames["best_false"].to_numpy())[::-1]
    n = len(false_scores)
    k = int(np.floor(rate * n))
    t = false_scores[k] if k < n else -np.inf
    t = np.nextafter(t, np.inf) if np.isfinite(t) else -np.inf
    op = operating_point(frames, has_smoke, t)
    return op.recall, op.false_alarm_rate
