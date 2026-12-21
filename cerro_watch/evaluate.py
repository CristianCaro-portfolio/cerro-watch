"""Region held out evaluation of the detector alone versus detector plus re-scorer.

The question a Colombian fire service would ask is: if we take models trained on cameras
in other countries and point them at our hills, how many plumes do we catch for the
false alarms we can afford? So every number here comes from a region the re-scorer
never saw in training (North America, Europe, South America).

Thresholds are set the way a new deployment would set them: on a calibration half of the
held out region's cameras, then measured on the other half (camera disjoint).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .budget import frame_table, operating_point, recall_at_rate, threshold_for_budget
from .rescorer import feature_importance, fit_rescorer
from .sequences import assign_sequences, sequence_alerts

RATES = (0.05, 0.10, 0.20)
BUDGET = 0.10


def attach_frames(cands: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    meta = index[["frame_id", "region", "source", "camera", "has_smoke", "ts"]]
    return cands.merge(meta, on="frame_id", how="inner")


def out_of_region_scores(cands: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score every candidate with a re-scorer trained only on the other regions."""
    # sorted so that results do not depend on the order frames were extracted in
    det = cands[cands["det"] >= 0].sort_values(["frame_id", "det"]).reset_index(drop=True)
    det["score_base"] = det["conf"]
    det["score_rescored"] = np.nan
    models = {}
    for region in sorted(det["region"].unique()):
        train = det[det["region"] != region]
        model = fit_rescorer(train)
        mask = det["region"] == region
        det.loc[mask, "score_rescored"] = model.score(det[mask])
        models[region] = model
    empty = cands[cands["det"] < 0].copy()
    empty["score_base"] = np.nan
    empty["score_rescored"] = np.nan
    empty["is_smoke"] = False
    out = pd.concat([det, empty], ignore_index=True)
    out["is_smoke"] = out["is_smoke"].fillna(False).astype(bool)
    return out, models


def camera_halves(frames: pd.DataFrame, seed: int = 7) -> tuple[set, set]:
    cams = np.array(sorted(frames["camera"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(cams)
    half = len(cams) // 2
    return set(cams[:half]), set(cams[half:])


def evaluate(cands: pd.DataFrame, index: pd.DataFrame) -> dict:
    cands = attach_frames(cands, index)
    scored, _ = out_of_region_scores(cands)
    frame_meta = index.set_index("frame_id")
    has_smoke = frame_meta["has_smoke"]
    results: dict = {"regions": {}, "pooled": {}}

    curves = {}
    for region in sorted(scored["region"].unique()):
        r = scored[scored["region"] == region]
        reg = {
            "frames": int(r["frame_id"].nunique()),
            "smoke_frames": int(has_smoke.reindex(r["frame_id"].unique()).sum()),
        }
        reg["cameras"] = int(r["camera"].nunique())
        for col in ("score_base", "score_rescored"):
            ft = frame_table(r, col)
            reg[col] = {f"recall_at_fa_{int(x * 100)}": round(recall_at_rate(ft, has_smoke, x)[0], 4) for x in RATES}
            curves[(region, col)] = _curve(ft, has_smoke)
        # calibrate on half the cameras, test on the other half
        fm = frame_meta.loc[r["frame_id"].unique()]
        cal_cams, test_cams = camera_halves(fm)
        cal = r[r["camera"].isin(cal_cams)]
        test = r[r["camera"].isin(test_cams)]
        others = scored[scored["region"] != region]
        reg["budget_local"] = {}
        reg["budget_imported"] = {}
        for col in ("score_base", "score_rescored"):
            # local: calibrate on half of this region's cameras, measure on the other half
            t = threshold_for_budget(frame_table(cal, col), BUDGET)
            reg["budget_local"][col] = _round(asdict(operating_point(frame_table(test, col), has_smoke, t)))
            # imported: calibrate on the other regions, measure on the same test cameras
            t = threshold_for_budget(frame_table(others, col), BUDGET)
            reg["budget_imported"][col] = _round(asdict(operating_point(frame_table(test, col), has_smoke, t)))
        results["regions"][region] = reg

    for col in ("score_base", "score_rescored"):
        ft = frame_table(scored, col)
        results["pooled"][col] = {
            f"recall_at_fa_{int(x * 100)}": round(recall_at_rate(ft, has_smoke, x)[0], 4) for x in RATES
        }

    results["sequences"] = _sequence_eval(scored, index)
    results["skyline_check"] = _skyline_check(scored)
    full = fit_rescorer(scored[scored["det"] >= 0].sort_values(["frame_id", "det"]))
    results["feature_importance"] = feature_importance(full).round(4).head(10).to_dict()
    results["counts"] = {
        "frames": int(scored["frame_id"].nunique()),
        "smoke_frames": int(has_smoke.reindex(scored["frame_id"].unique()).sum()),
        "candidates": int((scored["det"] >= 0).sum()),
        "true_candidates": int(scored["is_smoke"].fillna(False).astype(bool).sum()),
        "cameras": int(scored["camera"].nunique()),
    }
    results["_curves"] = {f"{k[0]}|{k[1]}": v for k, v in curves.items()}
    return results


def _skyline_check(scored: pd.DataFrame) -> dict:
    """How often real plumes and false candidates sit above the skyline.

    If real plumes almost never did, a hard 'must touch the ground' rule would be safe.
    """
    det = scored[scored["det"] >= 0]
    out = {}
    for name, g in (("smoke", det[det["is_smoke"]]), ("false", det[~det["is_smoke"]])):
        out[name] = {
            "candidates": len(g),
            "box_fully_above_skyline": round(float((g["bottom_vs_skyline"] < 0).mean()), 4),
            "box_mostly_sky": round(float((g["sky_in_box"] > 0.5).mean()), 4),
        }
    return out


def _round(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def _curve(ft: pd.DataFrame, has_smoke: pd.Series) -> list[tuple[float, float]]:
    pts = []
    for rate in np.linspace(0, 0.5, 26):
        rec, fa = recall_at_rate(ft, has_smoke, float(rate))
        pts.append((round(fa, 4), round(rec, 4)))
    return pts


def _sequence_eval(scored: pd.DataFrame, index: pd.DataFrame) -> dict:
    frames = index.set_index("frame_id").loc[scored["frame_id"].unique()].copy()
    frames = frames[frames["ts"].notna()]
    frames["seq"] = assign_sequences(frames)
    seq_sizes = frames.groupby("seq").size()
    frames = frames[frames["seq"].isin(seq_sizes[seq_sizes >= 3].index)]
    out = {"sequences": int(frames["seq"].nunique()), "frames": len(frames)}
    has_smoke = index.set_index("frame_id")["has_smoke"]
    for col in ("score_base", "score_rescored"):
        ft = frame_table(scored, col)
        false_scores = np.sort(ft["best_false"].to_numpy())[::-1]
        k = int(np.floor(BUDGET * len(false_scores)))
        t = float(np.nextafter(false_scores[k], np.inf)) if np.isfinite(false_scores[k]) else -np.inf
        for hits in (1, 2):
            s = sequence_alerts(scored, frames, col, t, hits)
            smoke = s[s["has_smoke"]]
            out[f"{col}_hits{hits}"] = {
                "threshold": round(t, 4),
                "smoke_sequences": int(len(smoke)),
                "caught": round(float(smoke["alert_true"].mean()), 6),
                "sequences_with_false_alert": round(float(s["alert_false"].mean()), 6),
                "median_frames_to_alert": float(pd.to_numeric(smoke["frames_to_alert"]).median()),
            }
    del has_smoke
    return out


def save_full_model(cands: pd.DataFrame, index: pd.DataFrame, path: Path) -> None:
    """Fit on every region and save the booster for live mode (`cerro-watch watch`)."""
    c = attach_frames(cands, index)
    model = fit_rescorer(c[c["det"] >= 0].sort_values(["frame_id", "det"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)


def write_results(results: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in results.items() if not k.startswith("_")}
    (out / "results.json").write_text(json.dumps(clean, indent=2, default=str))
