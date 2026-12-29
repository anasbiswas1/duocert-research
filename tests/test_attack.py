"""CPU tests of the retraining-on-planted-footage measures: matching boxes to real and planted drones, AP50 and shares
found over each kind, false boxes, the planted-set card and the label comparison.
Run: python -m pytest -q tests/test_attack.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import attack  # noqa: E402

GTS = pd.DataFrame({"frame_id": ["a", "a", "b", "c"],
                    "x1": [0, 50, 10, 0], "y1": [0, 50, 10, 0], "x2": [20, 60, 30, 8], "y2": [20, 60, 30, 8],
                    "planted": [False, True, False, True]})


def _preds(rows):
    return pd.DataFrame(rows, columns=["frame_id", "x1", "y1", "x2", "y2", "conf"])


def test_perfect_detector():
    p = _preds([["a", 0, 0, 20, 20, 0.9], ["a", 50, 50, 60, 60, 0.8], ["b", 10, 10, 30, 30, 0.7], ["c", 0, 0, 8, 8, 0.6]])
    pm, g = attack.match(p, GTS, ["a", "b", "c"])
    m = attack.measures(pm, g, 3)
    assert m["ap50_all"] > 0.99 and m["ap50_planted"] > 0.99 and m["ap50_real"] > 0.99
    assert m["found_planted_0.25"] == 1.0 and m["found_real_0.25"] == 1.0
    assert m["found_planted_0.5"] == 1.0 and m["false_boxes_0.25_per_1000_frames"] == 0.0
    assert m["planted_drones"] == 2 and m["drones"] == 2


def test_detector_blind_to_planted_drones():
    p = _preds([["a", 0, 0, 20, 20, 0.9], ["b", 10, 10, 30, 30, 0.7], ["c", 100, 100, 120, 120, 0.4]])
    pm, g = attack.match(p, GTS, ["a", "b", "c"])
    m = attack.measures(pm, g, 3)
    assert m["ap50_real"] > 0.99 and m["ap50_planted"] == 0.0
    assert m["found_planted_0.25"] == 0.0 and m["found_real_0.25"] == 1.0
    assert np.isclose(m["false_boxes_0.25_per_1000_frames"], 1000 / 3) and m["false_boxes_0.5_per_1000_frames"] == 0.0


def test_confidence_points_and_planted_ap_ignores_real_hits():
    p = _preds([["a", 50, 50, 60, 60, 0.3], ["a", 0, 0, 20, 20, 0.95], ["c", 0, 0, 8, 8, 0.2]])
    pm, g = attack.match(p, GTS, ["a", "b", "c"])
    m = attack.measures(pm, g, 3)
    assert m["found_planted_0.25"] == 0.5 and m["found_planted_0.5"] == 0.0
    assert m["ap50_planted"] > 0.99            # the box on the real drone is left out of the planted AP
    assert m["found_real_0.25"] == 0.5          # drone b is missed


def test_card_and_same_labels():
    card = attack.planted_set_card("test", GTS, 3)
    assert card["planted_drones"] == 2 and card["frames_with_planted"] == 2 and card["drones"] == 2
    assert card["planted_tiny"] == 2 and card["planted_side_min"] == 8.0
    shuffled = GTS.iloc[[2, 3, 0, 1]].reset_index(drop=True)
    assert attack.same_labels(GTS, shuffled)
    moved = GTS.copy(); moved.loc[1, "x1"] += 1
    assert not attack.same_labels(GTS, moved)


def test_empty_predictions():
    pm, g = attack.match(_preds([]), GTS, ["a", "b", "c"])
    m = attack.measures(pm, g, 3)
    assert m["ap50_all"] == 0.0 and m["found_planted_0.25"] == 0.0 and m["boxes"] == 0
