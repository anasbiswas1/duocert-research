"""CPU tests of the federated helpers: one frame per second, the training list (design, Equation 1), C1-only
certificates at a site with incomplete labels, the pooled calibration against each site's own, and the detection
measures. Run: python -m pytest -q tests/test_federated.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import federated as fd  # noqa: E402
import replay as rp  # noqa: E402
import rounds as rd  # noqa: E402
from test_rounds import PROT, synthetic_round  # noqa: E402

COSTS = {"c_f": 1.0, "c_v": 0.15, "c_d": 0.5}


@pytest.fixture(scope="module")
def world():
    ids, gts, cands, u = synthetic_round(n=400, seed=5)
    return rd.world_from(ids, gts, cands, u, PROT)


def test_one_fps_keeps_every_fifth_frame_of_each_recording():
    rows = []
    for rec, step, n, part in (("a", 4, 12, "seed"), ("b", 5, 7, "stream"), ("c", 4, 1, "test")):
        for i in range(n):
            rows.append({"frame_id": f"S4/{rec}/{i * step:06d}", "recording": rec, "partition": part, "round": 0})
    sp = pd.DataFrame(rows).sample(frac=1.0, random_state=0)
    got = fd.one_fps(sp)
    assert got.frame_id.tolist() == sorted(["S4/a/000000", "S4/a/000020", "S4/a/000040", "S4/b/000000", "S4/b/000025",
                                            "S4/c/000000"])
    assert (got.merge(sp, on="frame_id").partition_x == got.merge(sp, on="frame_id").partition_y).all()
    assert set(got.recording) == set(sp.recording)


def test_training_list_keeps_every_human_frame():
    rng = np.random.default_rng(0)
    human = [f"h{i}" for i in range(30)]
    machine = [f"m{i}" for i in range(100)]
    got = fd.training_list(human, machine, 50, rng)
    assert len(got) == 50 and set(human) <= set(got) and len(set(got) - set(human)) == 20
    assert fd.training_list(human, machine[:5], 50, rng) == sorted(human + machine[:5])
    r2 = fd.training_list([f"x{i}" for i in range(80)], [], 50, np.random.default_rng(1))
    assert len(r2) == 50 and len(set(r2)) == 50
    with pytest.raises(ValueError):
        fd.training_list(["a"], ["a"], 5, rng)


def test_fully_ignored_and_split_written():
    rows = {0: [(rd.CLS_POS, np.zeros(4))], 1: [], 2: [(rd.CLS_IGN, np.zeros(4))], 3: [], 4: [(rd.CLS_NEG, np.zeros(4))]}
    full = np.array([True, True, True, False, True])
    assert fd.fully_ignored(rows[1], True) and fd.fully_ignored(rows[2], True)
    assert not fd.fully_ignored(rows[0], True) and not fd.fully_ignored(rows[3], False) and not fd.fully_ignored(rows[4], True)
    hum, mac, ign = fd.split_written([f"p{i}" for i in range(5)], rows, full, human={3})
    assert hum == ["p3"] and mac == ["p0", "p4"] and ign == 2


def test_certify_site_blanks_c2_c3_and_keeps_the_split(world):
    w, X = world
    a = rd.certify_round(w, X, PROT, np.random.default_rng([7, 1]), 17, COSTS)
    b = fd.certify_site(w, X, PROT, np.random.default_rng([7, 1]), 17, COSTS, certs=("c1",))
    assert (a["A"] == b["A"]).all() and (a["pos"] == b["pos"]).all() and a["stats"]["c1_n"] == b["stats"]["c1_n"]
    assert not b["neg"].any() and not b["cov"].any() and b["stats"]["c2_n"] == 0 and np.isnan(b["stats"]["c3_fdp"])
    rows, full = rd.targets_duocert(w, b, "duocert")
    assert not any(c == rd.CLS_NEG for i in b["P"] for c, _ in rows[int(i)])   # no certified negatives in pool frames
    assert full[b["P"]].all()                                                 # nothing certified as covered


def test_pooled_draw_own_matches_replay_and_one_site_pools_to_itself(world):
    w, X = world
    rows = fd.pooled_draw([w], [X], PROT, 3, 0)
    assert len(rows) == 1
    r = rows[0]
    assert r["own_n"] == r["pooled_n"] and r["own_fdp"] == pytest.approx(r["pooled_fdp"])
    ref = rp.draw(w, X, PROT, np.random.default_rng([3, 0, 0]), 3, certs=("c1",))
    assert r["own_n"] == ref["c1_n"] and r["own_fdp"] == pytest.approx(ref["c1_fdp"])
    two = fd.pooled_draw([w, w], [X, X], PROT, 3, 1)
    assert len(two) == 2 and two[0]["pooled_n_all_sites"] == two[0]["pooled_n"] + two[1]["pooled_n"]
    t = fd.replay_pooled([w, w], [X, X], PROT, 3, 4, n_workers=1)
    s = fd.summarise_pooled(t, ["S1", "S4"], 0.1)
    assert len(t) == 6 and len(s) == 5 and set(s.calibration) == {"this site's audit", "pooled audits"}


def test_detection_measures():
    p = pd.DataFrame({"conf": [0.9, 0.8, 0.7, 0.6, 0.4], "tp": [True, False, True, False, True]})
    g = pd.DataFrame({"x1": range(4)})
    assert fd.recall_at_false_rate(p, g, 50, 0.01) == pytest.approx(0.25)      # no false box allowed
    assert fd.recall_at_false_rate(p, g, 100, 0.01) == pytest.approx(0.5)      # one false box allowed
    assert fd.recall_at_false_rate(p, g, 200, 0.01) == pytest.approx(0.75)
    assert fd.false_boxes_per_1000(p, 1000, 0.5) == pytest.approx(2.0)


def test_generators_differ_by_site_round_and_seed():
    a = fd.split_rng(1, 0, "S1", 2).random(3)
    assert not np.allclose(a, fd.split_rng(1, 0, "S4", 2).random(3))
    assert not np.allclose(a, fd.split_rng(1, 0, "S1", 3).random(3))
    assert not np.allclose(a, fd.split_rng(1, 1, "S1", 2).random(3))
    seeds = {fd.fit_seed(0, k, s, r) for k in range(10) for s in fd.SITE_INDEX for r in (2, 3, 4, 5)}
    assert len(seeds) == 120 and min(np.diff(sorted(seeds))) >= 2           # the second scorer uses seed + 1
    local = {fd.local_seed(k, r, j, s) for k in range(10) for r in range(1, 6) for j in range(10) for s in fd.SITE_INDEX}
    assert len(local) == 10 * 5 * 10 * 3


def test_label_records_round_trip(tmp_path, world):
    w, X = world
    res = fd.certify_site(w, X, PROT, np.random.default_rng([2, 2]), 12, COSTS, certs=("c1",))
    rows, full = rd.targets_duocert(w, res, "duocert")
    N = w["conf"].shape[0]
    ids = [f"S4/r/{i * 20:06d}" for i in range(N)]
    meta = pd.DataFrame({"frame_id": ids, "ext": ".jpg", "width": 640, "height": 512})
    recs = fd.label_records(ids, meta, rows, full, set(map(int, res["A"])))
    assert len(recs) == len(rows) and (recs.kind == "human").sum() == len(res["A"])
    assert ((recs.kind == "ignored") == [fd.fully_ignored(rows[i], bool(full[i])) for i in sorted(rows)]).all()
    src = tmp_path / "src"; src.mkdir()
    hum, mac = fd.materialise(tmp_path / "out", recs, src)
    assert len(hum) == len(res["A"]) and len(mac) == int((recs.kind == "machine").sum())
    ref = tmp_path / "ref"
    paths = rd.write_round(ref, ids, meta, rows, full, src)
    for p in paths:
        stem = Path(p).stem
        got = tmp_path / "out" / "labels" / f"{stem}.txt"
        assert not got.exists() or got.read_text() == (ref / "labels" / f"{stem}.txt").read_text()
    e = fd.empty_candidates()
    world_e, X_e = rd.world_from(ids[:5], pd.DataFrame({"frame_id": ids[:2], "x1": [1.0, 2.0], "y1": [1.0, 2.0], "x2": [9.0, 9.0],
                                                         "y2": [9.0, 9.0]}), e, np.zeros(5), PROT)
    assert world_e["gt_mask"].sum() == 2 and not world_e["mask"].any()
