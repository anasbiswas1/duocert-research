"""CPU tests of the site X transfer measures: the centre rule and the overlap rule, the fixed sample, drone AP by light,
drones found, birds called drones, boxes in videos without drones and the box-size check.
Run: python -m pytest -q tests/test_transfer.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import transfer as tf  # noqa: E402

FRAMES = pd.DataFrame({"frame_id": ["d1", "d2", "b1", "a1"], "recording": ["D", "D", "B", "A"],
                       "modality": ["visible", "thermal", "visible", "thermal"],
                       "video_class": ["drone", "drone", "bird", "airplane"]})
BOXES = pd.DataFrame({"frame_id": ["d1", "d2", "b1", "a1"], "cls": ["drone", "drone", "bird", "airplane"],
                      "x1": [0, 10, 20, 0], "y1": [0, 10, 20, 0], "x2": [10, 20, 30, 40], "y2": [10, 20, 30, 40]})


def _preds(rows):
    return pd.DataFrame(rows, columns=["frame_id", "x1", "y1", "x2", "y2", "conf"])


def test_perfect_drone_detector_that_ignores_birds():
    for rule, key in (("centre", "ap_drone"), ("iou", "ap50_drone")):
        m = tf.measures(_preds([["d1", 0, 0, 10, 10, 0.9], ["d2", 10, 10, 20, 20, 0.8]]), BOXES, FRAMES, rule=rule)
        assert m[key] > 0.99 and m[f"{key}_visible"] > 0.99 and m[f"{key}_thermal"] > 0.99
        assert m["drones_found_0.25"] == 1.0 and m["birds_called_drone_0.25"] == 0.0
        assert m["boxes_non_drone_videos_0.25_per_1000"] == 0.0 and m["false_boxes_drone_videos_0.5_per_1000"] == 0.0


def test_small_box_inside_a_loose_label_counts_only_under_the_centre_rule():
    p = _preds([["d1", 3, 3, 7, 7, 0.9], ["b1", 24, 24, 27, 27, 0.6]])
    c = tf.measures(p, BOXES, FRAMES, rule="centre"); o = tf.measures(p, BOXES, FRAMES, rule="iou")
    assert c["drones_found_0.25"] == 0.5 and o["drones_found_0.25"] == 0.0
    assert c["birds_called_drone_0.5"] == 1.0 and o["birds_called_drone_0.5"] == 0.0


def test_bird_called_a_drone_and_boxes_in_other_videos():
    p = _preds([["d1", 0, 0, 10, 10, 0.9], ["b1", 21, 21, 31, 31, 0.6], ["a1", 0, 0, 40, 40, 0.3], ["d2", 50, 50, 60, 60, 0.7]])
    m = tf.measures(p, BOXES, FRAMES)
    assert m["birds_called_drone_0.25"] == 1.0 and m["birds_called_drone_0.5"] == 1.0
    assert np.isclose(m["boxes_non_drone_videos_0.25_per_1000"], 1000.0) and np.isclose(m["boxes_non_drone_videos_0.5_per_1000"], 500.0)
    assert np.isclose(m["boxes_airplane_videos_0.5_per_1000"], 0.0) and np.isclose(m["boxes_bird_videos_0.5_per_1000"], 1000.0)
    assert m["drones_found_0.25"] == 0.5 and np.isclose(m["false_boxes_drone_videos_0.5_per_1000"], 500.0)


def test_centre_matching_is_one_to_one():
    gt = np.array([[0, 0, 20, 20], [5, 5, 25, 25]], float)
    pred = np.array([[8, 8, 12, 12], [9, 9, 13, 13], [10, 10, 14, 14]], float)
    m = tf.match_centre_frame(pred, np.array([0.9, 0.8, 0.7]), gt)
    assert sorted(m[m >= 0].tolist()) == [0, 1] and (m == -1).sum() == 1


def test_sample_is_fixed_and_capped():
    fr = pd.DataFrame({"frame_id": [f"r{r}/{i:03d}" for r in range(3) for i in range(7)],
                       "recording": [f"r{r}" for r in range(3) for _ in range(7)]})
    a = tf.sample_frames(fr, 4, np.random.default_rng(5)); b = tf.sample_frames(fr, 4, np.random.default_rng(5))
    assert len(a) == 12 and a.frame_id.tolist() == b.frame_id.tolist() and a.groupby("recording").size().max() == 4


def test_card_and_box_sizes():
    card = tf.sample_card(FRAMES, BOXES)
    assert set(card.video_class) == {"drone", "bird", "airplane"} and card.frames.sum() == 4
    sizes = tf.box_sizes(_preds([["d1", 3, 3, 7, 7, 0.9]]), BOXES, FRAMES)
    assert len(sizes) == 1 and np.isclose(sizes.width_ratio.iloc[0], 0.4)
