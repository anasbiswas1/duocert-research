"""CPU tests of the paper figures of the federated run. Run: python -m pytest -q tests/test_paperfed.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import paperfed  # noqa: E402


def _rounds():
    rows = []
    for m in ("duocert3", "b2", "b1"):
        for s in ("S1", "S4", "S5"):
            for k in (0, 1):
                for r in (2, 3):
                    rows.append({"method": m, "site": s, "seed": k, "round": r, "drones_labelled": 60, "drones_ignored": 10 if m == "duocert3" else 0,
                                 "drones_background": 0 if m == "duocert3" else 30, "drones_unused": 0, "positives": 80, "wrong_positives": 8})
    return pd.DataFrame(rows)


def test_label_shares_per_100():
    sh = paperfed.label_shares(_rounds())
    d = sh[(sh.method == "duocert3") & (sh.site == "S1") & (sh.seed == 0)].iloc[0]
    assert d.background == pytest.approx(0.0) and d.ignored == pytest.approx(100 * 20 / 140) and d.wrong == pytest.approx(10.0)
    b = sh[(sh.method == "b2") & (sh.site == "S4") & (sh.seed == 1)].iloc[0]
    assert b.background == pytest.approx(100 * 60 / 180) and b.ignored == pytest.approx(0.0)


def test_figures_are_written(tmp_path):
    paperfed.fig_labels(paperfed.label_shares(_rounds()), tmp_path / "labels.png")
    pt = []
    for m in ("duocert3", "duocert_noc", "b2", "b1"):
        for k in (0, 1):
            for tr in ("clean footage", "adaptive planted footage at S1"):
                for test in ("notebook 12", "adaptive"):
                    pt.append({"method": m, "seed": k, "training": tr, "test": test, "ap50_planted": 0.1 + 0.01 * k})
    pt = pd.DataFrame(pt)
    pt17 = pt[(pt.test == "notebook 12") & (pt.method != "duocert_noc")].replace({"adaptive planted footage at S1": "planted footage at S1"})
    fates = pd.DataFrame([{"method": m, "seed": k, **{f"share_{c}": v for c, v in zip(("labelled", "ignored", "background", "unused"), sh)}}
                          for m, sh in (("duocert3", (0.1, 0.9, 0, 0)), ("duocert_noc", (0.1, 0, 0.9, 0)), ("b2", (0.1, 0, 0.9, 0)),
                                        ("b1", (0.1, 0, 0, 0.9))) for k in (0, 1)])
    paperfed.fig_attacks(pt17, pt, fates, tmp_path / "attacks.png")
    for name in ("labels.png", "attacks.png"):
        assert (tmp_path / name).stat().st_size > 10_000
