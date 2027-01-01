"""CPU tests of the federated results helpers. Run: python -m pytest -q tests/test_fedresults.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate  # noqa: E402
import fedresults as fr  # noqa: E402


def test_holm():
    got = fr.holm([0.01, 0.04, np.nan, 0.03])
    assert got[0] == pytest.approx(0.03) and got[3] == pytest.approx(0.06) and got[1] == pytest.approx(0.06) and np.isnan(got[2])


def test_weighted_ap_equals_plain_ap_with_unit_weights():
    rng = np.random.default_rng(0)
    tp = rng.random(200) < 0.6
    conf = rng.random(200)
    ref = evaluate.average_precision(tp, conf, 150)[0]
    assert fr.weighted_ap(tp, conf, np.ones(200), 150) == pytest.approx(ref, abs=1e-9)
    double = fr.weighted_ap(np.concatenate([tp, tp]), np.concatenate([conf, conf]), np.ones(400), 300)
    assert fr.weighted_ap(tp, conf, np.full(200, 2.0), 300) == pytest.approx(double, abs=1e-9)


def test_recording_bootstrap_runs_and_brackets_the_point():
    rng = np.random.default_rng(1)
    frames = pd.DataFrame({"frame_id": [f"f{i}" for i in range(60)], "rec": [f"r{i // 6}" for i in range(60)]})
    gts = pd.DataFrame({"frame_id": frames.frame_id})
    matched = {}
    for m, q in (("a", 0.8), ("b", 0.5)):
        for k in range(3):
            matched[(m, k)] = pd.DataFrame({"frame_id": frames.frame_id, "conf": rng.random(60), "tp": rng.random(60) < q})
    t = fr.recording_bootstrap(matched, gts, frames.set_index("frame_id").rec, [("a", "b")], 200, 3)
    r = t.iloc[0]
    assert r.ci_low <= r.mean_diff <= r.ci_high and r.recordings == 10


def test_pass_rules_and_tables():
    rows = []
    for k in range(10):
        for m, base in (("duocert", 0.82), ("b2", 0.80), ("b1", 0.79)):
            rows.append({"method": m, "seed": k, "ap50_mean": base + 0.001 * k, "ap_tiny": base - 0.1 + (0.02 if m == "duocert" else 0),
                         "ap_all_tiny_sites": base, "false_boxes_mean": 100 - (10 if m == "duocert" else 0) + k,
                         "x_birds_called_drone": 0.2 + (0.01 if m == "duocert" else 0)})
    t = pd.DataFrame(rows)
    p = fr.paired_all(t, ["ap50_mean", "ap_tiny", "ap_all_tiny_sites", "false_boxes_mean", "x_birds_called_drone"],
                      [("duocert", "b2"), ("duocert", "b1")])
    rules = fr.pass_rules(t, p)
    assert rules["q1_headline"]["passed"] and rules["q1_tiny"]["passed"] and rules["q1_false_boxes"]["passed"]
    assert not rules["q3_birds"]["passed"]


def test_pass_rules_for_a_named_duocert_run():
    rows = []
    for k in range(10):
        for m, base in (("duocert3", 0.83), ("duocert", 0.78), ("b2", 0.80), ("b1", 0.79)):
            rows.append({"method": m, "seed": k, "ap50_mean": base + 0.001 * k, "ap_tiny": base, "ap_all_tiny_sites": base,
                         "false_boxes_mean": 100 + k, "x_birds_called_drone": 0.2})
    t = pd.DataFrame(rows)
    pairs = [("duocert3", "b2"), ("duocert3", "b1"), ("duocert", "b2"), ("duocert", "b1")]
    p = fr.paired_all(t, ["ap50_mean", "ap_tiny", "ap_all_tiny_sites", "false_boxes_mean", "x_birds_called_drone"], pairs)
    assert fr.pass_rules(t, p, "duocert3")["q1_headline"]["passed"]
    assert not fr.pass_rules(t, p, "duocert")["q1_headline"]["passed"]
    assert fr.SHORT["duocert3"] == "DuoCert" and fr.FED_NAMES["duocert"].endswith("C1 only at S4 and S5")
