"""CPU tests of the candidate builder and the scorers (plan v2, Sections 6.1 and 6.3): stability, the Eigen-CAM share,
mirrored detector runs, labels on the padded arrays, the recall ceiling, the operator, and one certified split.
Run: python -m pytest -q tests/test_candidates.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import candidates as cd  # noqa: E402
import certify as cf  # noqa: E402
import evaluate as ev  # noqa: E402
import scorers as sc  # noqa: E402
import synth  # noqa: E402

PROTOCOL = {"tau_p": 0.3, "tau_c": 0.3, "tau_n": 0.1, "Q": 3, "c_min": 0.05, "c_low": 0.001, "alpha": 0.1, "beta": 0.1,
            "gamma": 0.1, "n_audit": 100, "triage_share": 0.10, "n_check": 200}


def _boxes(fid, rows, conf=None):
    rows = np.asarray(rows, float)
    d = pd.DataFrame({"frame_id": fid, "x1": rows[:, 0], "y1": rows[:, 1], "x2": rows[:, 2], "y2": rows[:, 3]})
    return d.assign(conf=conf) if conf is not None else d


def test_stability_of_equation_4():
    cands = _boxes("a", [[0, 0, 10, 10], [50, 50, 60, 60], [100, 100, 110, 110]], [0.9, 0.5, 0.2])
    same = cands.copy()
    half = _boxes("a", [[0, 0, 10, 10], [55, 50, 65, 60]], [0.5, 0.5])
    none = cands.iloc[0:0]
    k = cd.stability(cands, [same, half, none])
    assert k == pytest.approx([(1 + 1 + 0) / 3, (1 + 50 / 150 + 0) / 3, (1 + 0 + 0) / 3])


def test_coverage_score_and_candidates():
    base = pd.concat([_boxes("a", [[0, 0, 5, 5], [9, 9, 20, 20], [1, 1, 3, 3]], [0.8, 0.04, 0.002]),
                      _boxes("b", [[0, 0, 5, 5]], [0.3])], ignore_index=True)
    cands, u = cd.build_candidates(base, 0.05)
    assert list(cands.conf.round(3)) == [0.8, 0.3]
    assert u.to_dict() == pytest.approx({"a": 0.04})            # frame b has nothing below the floor: u = 0 by default


def test_letterbox_and_eigencam():
    img = np.zeros((90, 160, 3), np.uint8)
    out, r, left, top = cd.letterbox(img, 320)
    assert out.shape == (320, 320, 3) and r == 2.0 and left == 0 and top == 70
    act = torch.zeros(8, 6, 6)
    act[:, 2, 3] = torch.arange(1, 9, dtype=torch.float32)        # one strong location
    act += 0.01 * torch.rand(8, 6, 6, generator=torch.Generator().manual_seed(0))
    cam = cd.eigencam(act)
    assert cam.shape == (6, 6) and (cam >= 0).all() and cam.argmax() == 2 * 6 + 3


def _tiny_checkpoint(tmp_path):
    import train as tr
    torch.manual_seed(0)
    m = tr.build_model("yolo11n.yaml")
    tr.save_checkpoint(m, tmp_path / "m.pt", {"imgsz": 64})
    return tmp_path / "m.pt", m


def test_cam_shares_and_mirrored_runs(tmp_path):
    from ultralytics import YOLO
    path, m = _tiny_checkpoint(tmp_path)
    rng = np.random.default_rng(1)
    paths, ids = [], []
    for i in range(3):
        im = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
        p = tmp_path / f"f{i}.png"; cv2.imwrite(str(p), im); paths.append(p); ids.append(f"f{i}")
        cv2.imwrite(str(tmp_path / f"g{i}.png"), cv2.flip(im, 1))
    cands = pd.concat([_boxes(f, [[0, 0, 96, 96], [10, 10, 40, 30]], [0.5, 0.5]) for f in ids], ignore_index=True)
    shares = cd.cam_shares(m, paths, ids, cands, 64, "cpu", batch=2)
    assert shares[0::2] == pytest.approx(1.0, abs=1e-6)            # the whole frame holds all of the map
    assert ((shares >= 0) & (shares <= 1 + 1e-9)).all()
    model = YOLO(str(path))
    a = cd.detect(model, paths, ids, 64, 0.0001, 0.7, 20, 2, "cpu", flip=True)
    b = cd.detect(model, [tmp_path / f"g{i}.png" for i in range(3)], ids, 64, 0.0001, 0.7, 20, 2, "cpu")
    assert len(a) == len(b) > 0
    w = 96.0
    assert np.allclose(a[["x1", "x2"]].to_numpy(), np.stack([w - b.x2, w - b.x1], 1), atol=1e-3)
    assert np.allclose(a.conf, b.conf)


def test_labels_and_recall_ceiling():
    cands = pd.concat([_boxes("a", [[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60], [80, 80, 90, 90]], [0.9, 0.8, 0.7, 0.6]),
                       _boxes("b", [[0, 0, 10, 10]], [0.4])], ignore_index=True)
    gts = pd.concat([_boxes("a", [[0, 0, 10, 10], [80, 80, 90, 90]]), _boxes("b", [[100, 100, 140, 140]])], ignore_index=True)
    arr = cd.frame_arrays(["a", "b"], cands, gts, min_cols=3)
    lab = cd.labels(arr, 0.3, 0.1, 0.3)
    Y = lab["Y"][arr["row"], arr["col"]]; W = lab["W"][arr["row"], arr["col"]]
    assert Y.tolist() == [True, False, False, True, False]          # the duplicate is not a correct box
    assert W.tolist() == [True, True, False, True, False]
    assert lab["Z"].tolist() == [False, True]
    rc = cd.recall_ceiling(arr, lab, 3, 0.3).set_index("size_group")
    assert rc.loc["all", "drones"] == 3
    assert rc.loc["all", "share_with_candidate"] == pytest.approx(2 / 3)
    assert rc.loc["all", "share_in_top_q"] == pytest.approx(1 / 3)  # the fourth box of frame a is outside the top 3


def test_operator_and_uncertainty():
    assert sc.operator(np.array([True, False, False]), np.array([True, True, False])).tolist() == [2, 1, 0]
    pick = sc.most_uncertain(np.array([0.1, 0.52, 0.9, 0.45, 0.5]), 3, np.random.default_rng(0))
    assert sorted(pick.tolist()) == [1, 3, 4]
    const = sc.fit(np.zeros((5, 2)), np.ones(5), 0)
    assert np.allclose(const.predict_proba(np.zeros((3, 2)))[:, 1], 1.0)


def test_one_split_on_a_synthetic_round():
    rng = np.random.default_rng(3)
    w = synth.make_round(rng, 1200, synth.scenario("base"), PROTOCOL)
    world = {"conf": w["conf"], "mask": w["mask"], "Y": w["Y"], "W": w["W"], "u": w["u"], "Z": w["Z"]}
    X = np.stack([w["conf"], 1 - w["s"], w["r"], rng.random(w["conf"].shape)], -1)
    rows, imp = sc.run_splits(world, X, PROTOCOL, 4, 7, ["conf", "a", "b", "noise"])
    assert len(rows) == 4 and len(imp) == 4
    assert (rows.checked <= 200).all() and (rows.confirmed + rows.redrawn + rows.rejected == rows.checked).all()
    assert rows.auroc_correct_scorer.mean() > 0.7 and rows.auroc_touch_scorer.mean() > 0.7
    floor = cf.smallest_admission(100, 0.1)
    for c in ("c1", "c3"):
        assert ((rows[f"{c}_share"] == 0) | (rows[f"{c}_share"] >= floor - 1e-12)).all()
        assert ((rows[f"{c}_fdp"] >= 0) & (rows[f"{c}_fdp"] <= 1)).all()


def test_ap_with_no_prediction_is_zero():
    assert ev.average_precision(np.zeros(0, bool), np.zeros(0), 4) == (0.0, 0.0)


def test_round_tables_on_a_synthetic_round():
    rng = np.random.default_rng(5)
    w = synth.make_round(rng, 400, synth.scenario("base"), PROTOCOL)
    ids = [f"f{i}" for i in range(400)]
    r, c = np.nonzero(w["mask"])
    cands = pd.DataFrame({"frame_id": np.array(ids)[r], "x1": w["cand"][r, c, 0], "y1": w["cand"][r, c, 1],
                          "x2": w["cand"][r, c, 2], "y2": w["cand"][r, c, 3], "conf": w["conf"][r, c]})
    cands = cands.assign(stability=rng.random(len(cands)), log_area=0.0, aspect=1.0, track_length=1.0,
                         track_mean_conf=cands.conf, track_residual=0.0, recovered=0.0, cam_share=0.0)
    gr, gc = np.nonzero(w["gt_mask"])
    gts = pd.DataFrame({"frame_id": np.array(ids)[gr], "x1": w["gt"][gr, gc, 0], "y1": w["gt"][gr, gc, 1],
                        "x2": w["gt"][gr, gc, 2], "y2": w["gt"][gr, gc, 3]})
    prot = {**PROTOCOL, "n_audit": 50, "n_check": 80}
    out = sc.round_tables(ids, gts, cands, w["u"], prot, 3, 11, label="test")
    assert out["summary"]["frames"] == 400 and out["summary"]["candidates"] == len(cands)
    assert len(out["splits"]) == 3 and (out["splits"]["model"] == "test").all()
    again = sc.round_tables(ids, gts, cands, w["u"], prot, 3, 11, label="test")
    assert out["splits"].equals(again["splits"])                       # same seed, same splits: paired comparisons
    assert out["recall"].set_index("size_group").loc["all", "drones"] == len(gts)


def test_coverage_score_leaves_out_weak_boxes_on_candidates():
    base = pd.concat([_boxes("a", [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], [0.9, 0.04, 0.01]),
                      _boxes("b", [[0, 0, 10, 10], [2, 0, 12, 10]], [0.8, 0.03]),
                      _boxes("c", [[5, 5, 9, 9]], [0.002])], ignore_index=True)
    cands = base[base.conf >= 0.05].reset_index(drop=True)
    u = cd.coverage_away(base, cands, ["a", "b", "c", "d"], 0.05)
    assert u == pytest.approx([0.01, 0.0, 0.002, 0.0])
    assert cd.coverage_away(base, cands, ["a"], 0.05, tau_away=1.01) == pytest.approx([0.04])
