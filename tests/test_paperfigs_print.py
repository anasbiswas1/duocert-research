"""CPU test: every print-size paper figure draws at 600 dpi and fits a 17 cm text width, from the committed reports.
Run: python -m pytest -q tests/test_paperfigs_print.py"""
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import paperfigs_print as pp  # noqa: E402

R = ROOT / "reports"


def _check(path):
    im = Image.open(path)
    assert round(im.info["dpi"][0]) == 600
    assert im.size[0] / 600 <= 6.75


def test_schematics(tmp_path):
    pp.fig_framework(tmp_path / "f.png"); pp.fig_targets(tmp_path / "t.png")
    _check(tmp_path / "f.png"); _check(tmp_path / "t.png")


@pytest.mark.skipif(not (R / "07_test_eval.csv").exists(), reason="reports not present")
def test_result_figures(tmp_path):
    pp.fig_validity(pd.read_csv(R / "05_validity.csv"), pd.read_csv(R / "05_broken.csv"), tmp_path / "v.png")
    pp.fig_stress(pd.read_csv(R / "08_validity.csv"), pd.read_csv(R / "08_fates.csv"), tmp_path / "s.png")
    pp.fig_ablations(pd.read_csv(R / "09_ablations.csv"), tmp_path / "a.png")
    t = pd.read_csv(R / "06_test_eval.csv")
    sd = float(pd.read_csv(R / "03b_dev_eval.csv").set_index("model").loc["s1_only", "ap50"])
    pp.fig_rounds(t[t.method != "round1"], pd.read_csv(R / "06_dev_rounds.csv"), pd.read_csv(R / "06_labels.csv"), sd,
                  float(t[t.method == "round1"].ap50.iloc[0]), tmp_path / "r.png")
    t7 = pd.read_csv(R / "07_test_eval.csv"); s7 = pd.read_csv(R / "07_test_ap_by_size.csv")
    pp.fig_one_round(t7[t7.method != "round1"], s7[s7.method != "round1"], pd.read_csv(R / "07_targets.csv"),
                     float(t7[t7.method == "round1"].ap50.iloc[0]),
                     float(s7[(s7.method == "round1") & (s7.size_group == "tiny")].ap.iloc[0]), tmp_path / "o.png")
    for n in ("v.png", "s.png", "a.png", "r.png", "o.png"):
        _check(tmp_path / n)
