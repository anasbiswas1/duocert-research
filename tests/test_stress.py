"""CPU tests of the stress module: the image changes, planting without overlap, the written round, the planted flag
laid out like the ground-truth arrays, and the fate of selected drones in a method's labels.
Run: python -m pytest -q tests/test_stress.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import candidates as cd  # noqa: E402
import rounds as rd  # noqa: E402
import stress as stx  # noqa: E402


def test_image_changes():
    img = np.full((40, 60, 3), 100, np.uint8)
    f = stx.fog(img)
    assert f.shape == img.shape and f.mean() > img.mean()
    d = stx.low_light(img, np.random.default_rng(0))
    assert d.mean() < img.mean() * 0.5
    crop = np.random.default_rng(1).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    b = stx.bird_like(crop)
    assert b.shape == (10, 15, 3) and b.std() < crop.std()


def test_plant_avoids_existing_boxes():
    rng = np.random.default_rng(0)
    img = np.zeros((100, 100, 3), np.uint8)
    patch = np.full((8, 8, 3), 255, np.uint8)
    for _ in range(20):
        out, box = stx.plant(img, patch, np.array([[0, 0, 60, 100]]), rng)
        assert box is not None and box[0] >= 60 and out[int(box[1]), int(box[0])].max() == 255


def test_make_variant_and_planted_layout(tmp_path):
    rng = np.random.default_rng(0)
    imgs = {}
    frames = []
    for k in range(6):
        im = rng.integers(0, 120, (60, 80, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", im)
        imgs[f"f{k}"] = buf.tobytes()
        frames.append({"frame_id": f"f{k}", "ext": ".jpg", "width": 80, "height": 60})
    frames = pd.DataFrame(frames)
    gts = pd.DataFrame({"frame_id": ["f0", "f1", "f1"], "x1": [5, 5, 40], "y1": [5, 5, 30], "x2": [20, 15, 55], "y2": [20, 15, 45]})
    donors = [np.full((16, 16, 3), 220, np.uint8)]
    lab = stx.make_variant("planted", frames, gts, lambda r: imgs[r["frame_id"]], tmp_path / "v", rng, donors, share=1.0)
    assert lab.planted.sum() == 6 and (~lab.planted).sum() == 3
    assert len(list((tmp_path / "v" / "images").glob("*.jpg"))) == 6
    assert len((tmp_path / "v" / "labels" / "f1.txt").read_text().splitlines()) == 3
    ids = frames.frame_id.tolist()
    arr = cd.frame_arrays(ids, pd.DataFrame(columns=["frame_id", *cd.BOX, "conf"]), lab, 3)
    m = stx.planted_mask(ids, lab)
    assert (m & arr["gt_mask"]).sum() == 6 and not (m & ~arr["gt_mask"]).any()
    fog_lab = stx.make_variant("fog", frames, gts, lambda r: imgs[r["frame_id"]], tmp_path / "f", rng, donors)
    assert not fog_lab.planted.any() and len(fog_lab) == 3


def test_fate_counts():
    world = {"conf": np.zeros((2, 1)), "gt": np.array([[[0, 0, 10, 10], [50, 50, 60, 60]], [[0, 0, 10, 10], [0, 0, 0, 0]]], float),
             "gt_mask": np.array([[True, True], [True, False]])}
    mask = np.array([[True, True], [True, False]])
    rows = {0: [(rd.CLS_POS, np.array([0, 0, 10, 10])), (rd.CLS_IGN, np.array([45, 45, 65, 65]))], 1: []}
    f = stx.fate(world, rows, np.array([False, False]), mask, 0.3)
    assert f == {"drones": 3, "labelled": 1, "ignored": 1, "background": 1, "unused": 0}
    f2 = stx.fate(world, {0: rows[0]}, np.array([False, True]), mask, 0.3)
    assert f2["unused"] == 1
