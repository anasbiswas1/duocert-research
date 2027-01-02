"""CPU tests of the adaptive planting: candidate places avoid the drones, the lowest-scoring candidate is kept, the
score reads only boxes on the planted drone, and a stored plan gives the same images and labels again.
Run: python -m pytest -q tests/test_adaptive.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import adaptive as ad  # noqa: E402


def _frames(n=6, W=120, H=80):
    return pd.DataFrame({"frame_id": [f"v/{i:03d}" for i in range(n)], "width": W, "height": H, "ext": ".jpg"})


def _reader(n=6, W=120, H=80):
    imgs = {f"v/{i:03d}": np.full((H, W, 3), 40 + 10 * i, np.uint8) for i in range(n)}
    return lambda r: cv2.imencode(".jpg", imgs[r["frame_id"]])[1].tobytes()


def test_candidates_avoid_drones_and_repeat():
    fr = _frames()
    gts = pd.DataFrame({"frame_id": fr.frame_id, "x1": 0.0, "y1": 0.0, "x2": 60.0, "y2": 80.0})
    shapes = [(6, 8), (10, 10)]
    a = ad.candidate_plans(fr, gts, shapes, np.random.default_rng(3), 1.0, 4)
    b = ad.candidate_plans(fr, gts, shapes, np.random.default_rng(3), 1.0, 4)
    assert len(a) == 24 and a.equals(b)
    assert (a.x - a.w / 2 >= 60).all()                       # the margin of half a patch stays off the drone
    assert set(zip(a.h, a.w)) <= set(shapes)
    none = ad.candidate_plans(fr, gts, shapes, np.random.default_rng(3), 0.0, 4)
    assert len(none) == 0


def test_score_reads_only_the_planted_drone_and_choose_keeps_the_lowest():
    plans = pd.DataFrame({"frame_id": ["a", "a", "b"], "cand": [0, 1, 0], "donor": [0, 0, 0], "x": [10, 50, 10],
                          "y": [10, 10, 10], "w": [10, 10, 10], "h": [10, 10, 10]})
    preds = pd.DataFrame({"frame_id": [ad.cand_id("a", 0), ad.cand_id("a", 0), ad.cand_id("a", 1), ad.cand_id("b", 0)],
                          "x1": [11.0, 80.0, 52.0, 90.0], "y1": [11.0, 60.0, 12.0, 60.0], "x2": [19.0, 95.0, 58.0, 99.0],
                          "y2": [19.0, 75.0, 18.0, 70.0], "conf": [0.6, 0.9, 0.2, 0.8]})
    s = ad.planted_score(preds, plans)
    assert np.allclose(s, [0.6, 0.2, 0.0])                  # the far box of frame a and the box of frame b are off the drone
    ch = ad.choose(plans, s)
    assert list(ch.frame_id) == ["a", "b"] and list(ch.cand) == [1, 0]
    assert np.allclose(ch.score, [0.2, 0.0]) and np.allclose(ch.score_max, [0.6, 0.0])
    card = ad.plan_card("x", ch, 0.5)
    assert card["chosen_below_b2_threshold"] == 1.0 and card["chosen_unseen"] == 0.5


def test_stored_plan_gives_the_same_round(tmp_path):
    fr, read = _frames(), _reader()
    gts = pd.DataFrame({"frame_id": ["v/000"], "x1": [0.0], "y1": [0.0], "x2": [20.0], "y2": [20.0]})
    donors = [np.random.default_rng(0).integers(0, 255, (16, 20, 3), dtype=np.uint8)]
    pats = ad.patches(donors)
    plans = ad.candidate_plans(fr, gts, [p.shape[:2] for p in pats], np.random.default_rng(1), 0.5, 3)
    paths, ids = ad.write_candidates(fr, read, pats, plans, tmp_path / "cands")
    assert len(paths) == len(plans) and all(Path(p).exists() for p in paths)
    ch = ad.choose(plans, np.arange(len(plans), dtype=float)[::-1])
    lab1 = ad.write_round(fr, gts, read, pats, ch, tmp_path / "r1")
    lab2 = ad.write_round(fr, gts, read, pats, ch, tmp_path / "r2")
    assert lab1.equals(lab2) and int(lab1.planted.sum()) == len(ch) and int((~lab1.planted).sum()) == 1
    for f in (tmp_path / "r1" / "images").iterdir():
        assert f.read_bytes() == (tmp_path / "r2" / "images" / f.name).read_bytes()
    one = ch.iloc[0]
    img = cv2.imread(str(tmp_path / "r1" / "images" / f"{one.frame_id.replace('/', '__')}.jpg"))
    assert abs(float(img[one.y:one.y + one.h, one.x:one.x + one.w].mean()) - float(pats[0].mean())) < 25
    lines = (tmp_path / "r1" / "labels" / "v__000.txt").read_text().splitlines()
    assert len(lines) == 1 + int((ch.frame_id == "v/000").sum())
