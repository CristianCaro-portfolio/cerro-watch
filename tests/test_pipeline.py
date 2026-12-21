"""End to end checks on the derived candidate table shipped in data/derived."""

from pathlib import Path

import pandas as pd
import pytest

from cerro_watch.evaluate import attach_frames, evaluate, out_of_region_scores

DERIVED = Path(__file__).resolve().parent.parent / "data" / "derived"


@pytest.fixture(scope="module")
def tables():
    index = pd.read_parquet(DERIVED / "index.parquet")
    cands = pd.read_parquet(DERIVED / "candidates.parquet")
    # a reproducible slice keeps the test fast
    keep = pd.concat(
        [g.sample(min(len(g), 250), random_state=1) for _, g in index.groupby("region")], ignore_index=True
    )
    return keep, cands[cands["frame_id"].isin(keep["frame_id"])]


def test_every_candidate_is_scored_out_of_region(tables):
    index, cands = tables
    scored, models = out_of_region_scores(attach_frames(cands, index))
    det = scored[scored["det"] >= 0]
    assert det["score_rescored"].between(0, 1).all()
    assert set(models) == set(index["region"])


def test_evaluate_reports_all_regions(tables):
    index, cands = tables
    res = evaluate(cands, index)
    assert set(res["regions"]) == set(index["region"])
    for col in ("score_base", "score_rescored"):
        pooled = res["pooled"][col]
        assert 0 <= pooled["recall_at_fa_5"] <= pooled["recall_at_fa_10"] <= pooled["recall_at_fa_20"] <= 1
    bt = res["regions"]["south-america"]["budget_local"]["score_rescored"]
    assert bt["n_frames"] > 0
