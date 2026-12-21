"""Re-score detector candidates with the skyline and appearance cues.

LightGBM is a good fit: a few thousand rows, mixed scale features, non linear cut points
like "box bottom more than 5 percent above the skyline". The detector confidence is
given a monotone constraint, so the re-scorer can veto a detection but can never rank a
weaker detection above a stronger one that looks the same in every other way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import FEATURES

PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=7,
    min_data_in_leaf=40,
    bagging_fraction=0.8,
    bagging_freq=1,
    feature_fraction=0.8,
    lambda_l2=1.0,
    verbose=-1,
    num_threads=2,
    seed=7,
    deterministic=True,
)
N_ROUNDS = 100


@dataclass
class Rescorer:
    booster: object
    features: list[str]

    def score(self, cands: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(cands[self.features].to_numpy(dtype=np.float32))

    def save(self, path) -> None:
        self.booster.save_model(str(path))


def fit_rescorer(cands: pd.DataFrame, features: list[str] | None = None) -> Rescorer:
    import lightgbm as lgb

    feats = features or FEATURES
    if cands["is_smoke"].nunique() < 2:
        raise ValueError("training candidates need both smoke and non smoke examples")
    constraints = [1 if f == "conf" else 0 for f in feats]
    data = lgb.Dataset(
        cands[feats].to_numpy(dtype=np.float32),
        label=cands["is_smoke"].astype(int).to_numpy(),
        feature_name=list(feats),
        free_raw_data=True,
    )
    booster = lgb.train({**PARAMS, "monotone_constraints": constraints}, data, num_boost_round=N_ROUNDS)
    return Rescorer(booster=booster, features=feats)


def feature_importance(r: Rescorer) -> pd.Series:
    gain = r.booster.feature_importance(importance_type="gain")
    s = pd.Series(gain, index=r.features)
    return (s / s.sum()).sort_values(ascending=False)
