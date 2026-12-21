from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cerro_watch.alerts import Camera, bearing, compass, intersect
from cerro_watch.budget import clopper_pearson_upper, frame_table, operating_point, threshold_for_budget
from cerro_watch.data import parse_name, parse_yolo
from cerro_watch.detector import Box, decode, iou, letterbox, nms
from cerro_watch.features import detection_features, match_truth
from cerro_watch.sequences import assign_sequences, link_tracks
from cerro_watch.skyline import SkyMap, skyline_from_prob

# ---------- detector -------------------------------------------------------------


def test_nms_drops_overlapping_lower_score():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), iou_thr=0.5)
    assert keep == [0, 2]


def test_letterbox_and_decode_round_trip():
    from PIL import Image

    img = Image.new("RGB", (1280, 720))
    arr, scale, pad = letterbox(img, 1024)
    assert arr.shape == (1, 3, 1024, 1024)
    # a box centered in the original image, 128x72 px
    cx, cy = 640 * scale + pad[0], 360 * scale + pad[1]
    raw = np.zeros((1, 5, 1), dtype=np.float32)
    raw[0, :, 0] = [cx, cy, 128 * scale, 72 * scale, 0.9]
    (b,) = decode(raw, scale, pad, img.size, conf_floor=0.1, iou_thr=0.5)
    assert b.cx == pytest.approx(0.5, abs=1e-3)
    assert b.cy == pytest.approx(0.5, abs=1e-3)
    assert b.w == pytest.approx(0.1, abs=1e-3)
    assert b.h == pytest.approx(0.1, abs=1e-3)


def test_decode_respects_confidence_floor():
    raw = np.zeros((1, 5, 1), dtype=np.float32)
    raw[0, :, 0] = [100, 100, 10, 10, 0.01]
    assert decode(raw, 1.0, (0, 0), (200, 200), conf_floor=0.05, iou_thr=0.5) == []


@given(st.floats(0.1, 0.9), st.floats(0.1, 0.9), st.floats(0.01, 0.2), st.floats(0.01, 0.2))
def test_iou_is_symmetric_and_bounded(cx, cy, w, h):
    a = Box(cx, cy, w, h, 1.0)
    b = Box(0.5, 0.5, 0.1, 0.1, 1.0)
    assert iou(a, b) == pytest.approx(iou(b, a))
    assert 0.0 <= iou(a, b) <= 1.0
    assert iou(a, a) == pytest.approx(1.0)


# ---------- skyline and features -------------------------------------------------


def test_skyline_from_prob_finds_horizon():
    prob = np.zeros((100, 120), dtype=np.float32)
    prob[:40] = 1.0  # sky on the top 40 rows
    sl = skyline_from_prob(prob)
    assert sl.shape == (120,)
    assert np.allclose(sl, 0.4)


def test_skyline_ignores_single_column_spike():
    prob = np.zeros((100, 120), dtype=np.float32)
    prob[:40] = 1.0
    prob[:, 60] = 0.0  # an antenna reaching the top
    assert skyline_from_prob(prob)[60] == pytest.approx(0.4)


def _scene():
    rgb = np.full((200, 300, 3), 0.3, dtype=np.float32)
    rgb[:80] = [0.5, 0.7, 0.95]  # blue sky
    rgb[100:130, 140:170] = 0.75  # grey plume on terrain
    prob = np.zeros((200, 300), dtype=np.float32)
    prob[:80] = 1.0
    return rgb, SkyMap(prob=prob, skyline=skyline_from_prob(prob))


def test_features_place_boxes_against_skyline():
    rgb, sky = _scene()
    plume = Box(cx=155 / 300, cy=115 / 200, w=30 / 300, h=30 / 200, conf=0.6)
    cloud = Box(cx=0.2, cy=0.15, w=0.1, h=0.1, conf=0.6)
    f_plume, f_cloud = detection_features(rgb, sky, [plume, cloud])
    assert f_plume["bottom_vs_skyline"] > 0  # plume base below the skyline
    assert f_cloud["bottom_vs_skyline"] < 0  # cloud fully above it
    assert f_cloud["sky_in_box"] == pytest.approx(1.0)
    assert f_plume["sky_in_box"] == pytest.approx(0.0)
    assert f_plume["val_delta"] > 0  # brighter than its surroundings
    assert {f_plume["rank"], f_cloud["rank"]} == {0, 1}


def test_match_truth_center_rule():
    truth = [(0.5, 0.5, 0.4, 0.4)]
    assert match_truth(Box(0.5, 0.5, 0.05, 0.05, 1.0), truth)  # tight box inside a loose label
    assert not match_truth(Box(0.9, 0.9, 0.05, 0.05, 1.0), truth)


# ---------- budget ---------------------------------------------------------------


def test_clopper_pearson_upper_known_values():
    assert clopper_pearson_upper(0, 0) == 1.0
    # zero events in 22 trials: one sided 90 percent bound is about 0.0995
    assert clopper_pearson_upper(0, 22) == pytest.approx(1 - 0.1 ** (1 / 22), rel=1e-6)
    assert clopper_pearson_upper(5, 100) > 0.05


def _toy_cands():
    rows = []
    rng = np.random.default_rng(0)
    for i in range(200):
        smoke = i % 2 == 0
        if smoke:
            rows.append(dict(frame_id=f"f{i}", det=0, is_smoke=True, s=rng.uniform(0.4, 1.0)))
        rows.append(dict(frame_id=f"f{i}", det=1, is_smoke=False, s=rng.uniform(0.0, 0.6)))
    c = pd.DataFrame(rows)
    has = pd.Series({f"f{i}": i % 2 == 0 for i in range(200)})
    return c, has


def test_threshold_for_budget_meets_bound():
    c, has = _toy_cands()
    ft = frame_table(c, "s")
    t = threshold_for_budget(ft, budget=0.1)
    op = operating_point(ft, has, t)
    assert op.false_alarm_upper <= 0.1
    assert op.false_alarm_rate < 0.1
    assert 0 < op.recall <= 1


def test_tighter_budget_never_lowers_threshold():
    c, _ = _toy_cands()
    ft = frame_table(c, "s")
    assert threshold_for_budget(ft, 0.05) >= threshold_for_budget(ft, 0.2)


# ---------- sequences ------------------------------------------------------------


def test_assign_sequences_splits_on_gaps():
    f = pd.DataFrame(
        dict(
            camera=["a", "a", "a", "b"],
            ts=[
                datetime(2025, 1, 1, 10, 0),
                datetime(2025, 1, 1, 10, 5),
                datetime(2025, 1, 1, 12, 0),
                datetime(2025, 1, 1, 10, 0),
            ],
        )
    )
    seq = assign_sequences(f)
    assert seq.iloc[0] == seq.iloc[1]
    assert seq.iloc[1] != seq.iloc[2]
    assert seq.iloc[3] not in {seq.iloc[0], seq.iloc[2]}


@given(st.lists(st.floats(0.05, 0.85), min_size=1, max_size=8))
def test_static_plume_forms_one_track(xs):
    x = xs[0]
    per_frame = [[(x, 0.4, x + 0.05, 0.45, True)] for _ in xs]
    tracks = link_tracks(per_frame)
    assert len(tracks) == 1
    assert len(tracks[0].frames) == len(xs)


def test_far_apart_boxes_are_separate_tracks():
    per_frame = [[(0.1, 0.4, 0.15, 0.45, True), (0.8, 0.2, 0.85, 0.25, False)]] * 3
    tracks = link_tracks(per_frame)
    assert sorted(len(t.frames) for t in tracks) == [3, 3]


# ---------- data and alerts ------------------------------------------------------


@pytest.mark.parametrize(
    "name,source,camera",
    [
        ("hpwren_figlib_omemobocX01000_2020_07_28T05_17_37.jpg", "hpwren", "hpwren_figlib_omemobocx01000"),
        ("pyronear_force-06_cabanelle-125_2024-06-14t08-06-16.jpg", "pyronear", "pyronear_force-06_cabanelle-125"),
        ("chile_gupo-0347_326_fp_2025-01-29T11_34_48.jpg", "chile", "chile_gupo-0347_326"),
    ],
)
def test_parse_name(name, source, camera):
    s, c, ts = parse_name(name)
    assert (s, c) == (source, camera)
    assert ts is not None


def test_parse_yolo_skips_bad_lines():
    assert parse_yolo("0 0.5 0.5 0.1 0.2\n\nbad\n") == [(0.5, 0.5, 0.1, 0.2)]


CAM = Camera("c", "Test", 4.60, -74.05, heading_deg=90, hfov_deg=90, contact="x")


def test_bearing_center_and_edges():
    assert bearing(CAM, 0.5) == pytest.approx(90)
    assert bearing(CAM, 0.0) == pytest.approx(45)
    assert bearing(CAM, 1.0) == pytest.approx(135)
    assert compass(0) == "N" and compass(225) == "SO"


def test_two_bearings_cross_at_the_fire():
    a = Camera("a", "A", 4.60, -74.06, 0, 90, "x")
    b = Camera("b", "B", 4.60, -74.04, 0, 90, "x")
    # fire 2 km north of the midpoint: bearings from each camera
    lat, lon = intersect(a, 26.6, b, 360 - 26.6)
    assert lon == pytest.approx(-74.05, abs=2e-3)
    assert lat > 4.60
    assert intersect(a, 0, b, 0) is None  # parallel rays never meet
