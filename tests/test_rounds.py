"""CPU tests of the round module (plan v2, Sections 6.2 to 6.8 and 7.5): the certified split matches the scorer
module's split, training targets follow the precedence table for DuoCert and both ablations, the baselines' targets,
label quality on hidden ground truth, and the written YOLO files.
Run: python -m pytest -q tests/test_rounds.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import candidates as cd  # noqa: E402
import rounds as rd  # noqa: E402
import scorers as sc  # noqa: E402

PROT = {"tau_p": 0.3, "tau_c": 0.3, "tau_n": 0.1, "Q": 3, "c_min": 0.05, "c_low": 0.001, "alpha": 0.1, "beta": 0.1,
        "gamma": 0.1, "n_audit": 100, "triage_share": 0.10, "n_check": 200}
COSTS = {"c_f": 1.0, "c_v": 0.15, "c_d": 0.5}


def synthetic_round(n=600, seed=0):
    """Frames of 640 x 480 with one or two drones; each drone gets a tight box most of the time, sometimes a loose box
    or nothing; clutter boxes appear away from drones. Features follow the label with noise."""
    rng = np.random.default_rng(seed)
    ids, gts, cands, u = [], [], [], []
    for k in range(n):
        f = f"f{k:04d}"
        ids.append(f)
        for d in range(1 + int(rng.random() < 0.3)):
            x, y, s = rng.uniform(20, 560), rng.uniform(20, 400), rng.uniform(12, 50)
            g = [x, y, x + s, y + s]
            gts.append([f, *g])
            r = rng.random()
            if r < 0.75:
                cands.append([f, x + rng.normal(0, 1), y + rng.normal(0, 1), x + s, y + s, rng.uniform(0.4, 0.95), 1])
            elif r < 0.9:
                cands.append([f, x - s * 0.6, y - s * 0.6, x + s * 1.4, y + s * 1.4, rng.uniform(0.1, 0.6), 0])
        for _ in range(rng.poisson(0.6)):
            cx, cy = rng.uniform(0, 600), rng.uniform(0, 440)
            cands.append([f, cx, cy, cx + 20, cy + 20, rng.uniform(0.05, 0.5), 0])
        u.append(float(rng.uniform(0, 0.05)))
    gts = pd.DataFrame(gts, columns=["frame_id", *cd.BOX])
    c = pd.DataFrame(cands, columns=["frame_id", *cd.BOX, "conf", "good"]).sort_values(["frame_id", "conf"],
                                                                                     ascending=[True, False]).reset_index(drop=True)
    noise = rng.normal(0, 0.15, len(c))
    c = c.assign(stability=np.clip(0.5 + 0.4 * c.good + noise, 0, 1), log_area=np.log((c.x2 - c.x1) * (c.y2 - c.y1)),
                 aspect=(c.x2 - c.x1) / (c.y2 - c.y1), track_length=1.0, track_mean_conf=c.conf, track_residual=0.0,
                 recovered=0.0, cam_share=np.clip(0.3 + 0.5 * c.good + noise, 0, 1))
    return ids, gts, c, np.array(u)


@pytest.fixture(scope="module")
def round_world():
    ids, gts, cands, u = synthetic_round()
    world, X = rd.world_from(ids, gts, cands, u, PROT)
    res = rd.certify_round(world, X, PROT, np.random.default_rng([7, 0]), 70, COSTS)
    return ids, gts, cands, u, world, X, res


def test_certified_split_equals_scorer_split(round_world):
    ids, gts, cands, u, world, X, res = round_world
    ref = sc.run_split({k: world[k] for k in ("conf", "mask", "Y", "W", "u", "Z")}, X, PROT, np.random.default_rng([7, 0]), 70)
    for k in ("checked", "confirmed", "redrawn", "rejected", "c1_n", "c1_fdp", "c2_n", "c2_fdp", "c3_n", "c3_fdp"):
        assert res["stats"][k] == pytest.approx(ref[k]), k
    assert res["stats"]["cost"] == pytest.approx(100 + 0.15 * (ref["confirmed"] + ref["rejected"]) + 0.5 * ref["redrawn"])
    assert res["stats"]["c1_n"] > 0


def test_duocert_targets_follow_the_precedence_table(round_world):
    ids, gts, cands, u, world, X, res = round_world
    rows, full = rd.targets_duocert(world, res, "duocert")
    for i in res["A"]:
        assert not full[i]
        assert sum(c == rd.CLS_POS for c, _ in rows[i]) == int(world["gt_mask"][i].sum())
        assert all(c == rd.CLS_POS for c, _ in rows[i])
    assert full[res["T"]].all()
    cov = res["P"][res["cov"]]
    unc = res["P"][~res["cov"]]
    assert not full[cov].any() and full[unc].all()
    for i in cov:
        assert sum(c == rd.CLS_IGN for c, _ in rows[i]) <= int(world["mask"][i].sum())
    adm = int(((res["slots"][res["P"]] >= 0) & res["pos"]).sum())          # every admitted slot became a positive
    pool_pos = sum(sum(c == rd.CLS_POS for c, _ in rows[i]) for i in res["P"])
    assert adm - 5 <= pool_pos <= adm


def test_ablation_targets(round_world):
    ids, gts, cands, u, world, X, res = round_world
    rows, full = rd.targets_duocert(world, res, "no_c2c3")
    assert not full.any()
    assert all(c == rd.CLS_POS for rs in rows.values() for c, _ in rs)
    rows_l, full_l = rd.targets_duocert(world, res, "local")
    assert full_l[res["T"]].all() and not full_l[res["P"]].any()
    rows_d, _ = rd.targets_duocert(world, res, "duocert")
    for i in res["P"]:
        assert sum(c == rd.CLS_POS for c, _ in rows_l[i]) == sum(c == rd.CLS_POS for c, _ in rows_d[i])


def test_baselines_and_references(round_world):
    ids, gts, cands, u, world, X, res = round_world
    lab = np.arange(50)
    b1 = rd.targets_labelled(world, lab)
    assert sorted(b1) == list(range(50))
    q1 = rd.label_quality(world, b1, None, 0.3, 0.1)
    assert q1["wrong_positives"] == 0 and q1["drones_background"] == 0
    b2 = rd.targets_b2(world, lab, cands, ids, 0.5)
    assert len(b2) == len(ids)
    q2 = rd.label_quality(world, b2, None, 0.3, 0.1)
    assert q2["drones_labelled"] + q2["drones_ignored"] + q2["drones_background"] + q2["drones_unused"] == q2["drones"]
    assert q2["drones_unused"] == 0 and q2["drones_ignored"] == 0
    b5, st = rd.targets_b5(world, res, 0.1)
    assert st["b5_n"] > 0 and 0 <= st["b5_fdp"] <= 1
    r1 = rd.targets_r1(world, res)
    q = rd.label_quality(world, {i: r1[i] for i in res["P"]}, None, 0.3, 0.1)
    assert q["wrong_positives"] == 0


def test_duocert_label_quality_accounts_for_every_drone(round_world):
    ids, gts, cands, u, world, X, res = round_world
    rows, full = rd.targets_duocert(world, res, "duocert")
    q = rd.label_quality(world, rows, full, 0.3, 0.1)
    assert q["drones_unused"] == 0
    assert q["drones_labelled"] + q["drones_ignored"] + q["drones_background"] == q["drones"]
    qn = rd.label_quality(world, *rd.targets_duocert(world, res, "no_c2c3"), 0.3, 0.1)
    assert qn["drones_background"] >= q["drones_background"]


def test_yolo_files(tmp_path, round_world):
    ids, gts, cands, u, world, X, res = round_world
    txt = rd.yolo_text([(0, np.array([-5, 10, 50, 60])), (2, np.array([100, 100, 100.5, 120]))], True, 640, 480)
    lines = txt.splitlines()
    assert lines[0].startswith("0 ") and lines[-1] == "1 0.5 0.5 1.0 1.0" and len(lines) == 2
    cx, cy, w, h = map(float, lines[0].split()[1:])
    assert cx - w / 2 >= -1e-6 and w == pytest.approx(50 / 640)
    src = tmp_path / "src"; src.mkdir()
    frames = pd.DataFrame({"frame_id": ids[:3], "ext": ".jpg", "width": 640, "height": 480})
    for f in ids[:3]:
        (src / f"{f}.jpg").write_bytes(b"x")
    rows, full = rd.targets_duocert(world, res, "duocert")
    paths = rd.write_round(tmp_path / "m", ids, frames, {i: rows[i] for i in range(3)}, full, src)
    assert len(paths) == 3 and all(p.is_symlink() for p in paths)
    assert (tmp_path / "m" / "labels" / f"{ids[0]}.txt").exists()
    sample = rd.training_list([f"p{i}" for i in range(10)], 4, np.random.default_rng(0))
    assert len(sample) == 4 and len(set(sample)) == 4


def test_b2_threshold_picks_best_f1():
    gts = pd.DataFrame({"frame_id": ["a", "b"], "x1": [0, 0], "y1": [0, 0], "x2": [10, 10], "y2": [10, 10]})
    preds = pd.DataFrame({"frame_id": ["a", "a", "b"], "x1": [0, 50, 0], "y1": [0, 50, 0], "x2": [10, 60, 10],
                          "y2": [10, 60, 10], "conf": [0.9, 0.4, 0.6]})
    thr, table = rd.b2_threshold(preds, gts, ["a", "b"])
    assert thr == 0.5 and table.loc[table.threshold == 0.3, "precision"].item() == pytest.approx(2 / 3)
