"""CPU test: both schematic figures draw at 600 dpi.
Run: python -m pytest -q tests/test_paperfigs.py"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import paperfigs as pf  # noqa: E402


def test_schematics_draw(tmp_path):
    pf.fig_framework(tmp_path / "f.png")
    pf.fig_targets(tmp_path / "t.png")
    for name in ("f.png", "t.png"):
        im = Image.open(tmp_path / name)
        assert round(im.info["dpi"][0]) == 600 and im.size[0] > 7000


def test_result_figures_draw(tmp_path):
    import pandas as pd
    rows = [{"method": m, "seed": k, "ap50": 0.88 + 0.01 * i + 0.002 * k} for i, m in enumerate(("b1", "b2", "duocert")) for k in range(3)]
    test = pd.DataFrame(rows)
    dev = pd.DataFrame([{"method": m, "seed": k, "round": r, "ap50": 0.87 + 0.005 * r} for m in ("b1", "b2", "duocert")
                        for k in range(3) for r in (2, 3, 4, 5)])
    lab = pd.DataFrame([{"method": m, "seed": k, "round": r, "background_share": 0.2 if m == "b2" else 0.03,
                         "share_wrong_positives": 0.15 if m == "b2" else 0.04} for m in ("b1", "b2", "duocert")
                        for k in range(3) for r in (2, 3, 4, 5)])
    pf.fig_rounds(test, dev, lab, 0.876, 0.87, tmp_path / "r.png")
    ms = ("b1", "b2", "b5", "no_c2c3", "local", "duocert", "r1", "r2")
    t1 = pd.DataFrame([{"method": m, "seed": k, "ap50": 0.88 + 0.003 * i + 0.001 * k} for i, m in enumerate(ms) for k in range(3)])
    sz = pd.DataFrame([{"method": m, "seed": k, "size_group": "tiny", "ap": 0.4 + 0.01 * i} for i, m in enumerate(ms) for k in range(3)])
    q = pd.DataFrame([{"method": m, "seed": k, "drones": 1492, "drones_background": 10 * i, "share_wrong_positives": 0.01 * i}
                      for i, m in enumerate(ms) for k in range(3)])
    pf.fig_one_round(t1, sz, q, 0.876, 0.38, tmp_path / "o.png")
    for name in ("r.png", "o.png"):
        im = Image.open(tmp_path / name)
        assert round(im.info["dpi"][0]) == 600
