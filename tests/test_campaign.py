"""CPU tests of the main-experiment helpers: round 2 uses Stage 1's random generators, later rounds differ, the paired
comparison over seeds, and both figures draw from small tables.
Run: python -m pytest -q tests/test_campaign.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import campaign as cp  # noqa: E402


def test_round_two_generators_match_stage_one():
    base = 20261115
    for k in range(3):
        assert cp.split_rng(base, k, 2).random() == np.random.default_rng([base + 3, k]).random()
        assert cp.b1_rng(base, k, 2).random() == np.random.default_rng([base + 5, k]).random()
        assert cp.sample_rng(base, k, 2).random() == np.random.default_rng([base + 7, k, 2]).random()
        assert cp.fit_seed(base, k, 2) == base + 3 + 10 * k
        assert cp.train_seed(k, 2) == 1000 * k + 202
    assert cp.split_rng(base, 0, 3).random() != cp.split_rng(base, 0, 2).random()
    assert len({cp.fit_seed(base, k, r) for k in range(10) for r in (2, 3, 4, 5)}) == 40


def test_paired_comparison():
    v = pd.DataFrame({"a": [0.8, 0.82, 0.81, 0.83, 0.79], "b": [0.78, 0.8, 0.8, 0.8, 0.8]})
    out = cp.paired(v, "a", "b")
    assert out["mean_diff"] == pytest.approx(0.014) and out["seeds_won"] == 4 and out["seeds"] == 5
    assert out["ci_low"] <= out["mean_diff"] <= out["ci_high"]
    assert out["wilcoxon_p"] == pytest.approx(0.1875)
    same = cp.paired(pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]}), "a", "b")
    assert np.isnan(same["wilcoxon_p"]) and same["mean_diff"] == 0


def test_figures_draw(tmp_path):
    rng = np.random.default_rng(0)
    methods = ["b1", "b2", "duocert"]
    test = pd.DataFrame([{"method": m, "seed": k, "ap50": 0.85 + 0.01 * i + rng.normal(0, 0.003)} for i, m in enumerate(methods) for k in range(3)])
    sizes = pd.DataFrame([{"method": m, "seed": k, "size_group": g, "ap": 0.6 + 0.1 * j, "drones": 100}
                          for m in methods for k in range(3) for j, g in enumerate(["all", "tiny", "small", "medium"])])
    dev = pd.DataFrame([{"method": m, "seed": k, "round": r, "ap50": 0.87 + 0.002 * r} for m in methods for k in range(3) for r in (2, 3, 4, 5)])
    start = {"test_ap50": 0.84, "dev_ap50": 0.876, "test_ap50_tiny": 0.5, "test_ap50_small": 0.8, "test_ap50_medium": 0.9}
    cp.fig_main(test, sizes, dev, start, tmp_path / "main.png", methods)
    labels = pd.DataFrame([{"method": m, "seed": k, "round": r, "background_share": 0.1, "wrong_positives": 10}
                           for m in methods for k in range(3) for r in (2, 3, 4, 5)])
    rep = pd.DataFrame([{"round": r, "certificate": c, "mean": 0.06, "upper": 0.07} for r in (2, 3, 4, 5) for c in ("c1", "c2", "c3")])
    cp.fig_rounds(labels, rep, tmp_path / "rounds.png", methods)
    assert (tmp_path / "main.png").stat().st_size > 10000 and (tmp_path / "rounds.png").stat().st_size > 10000
