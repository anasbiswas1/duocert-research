"""CPU tests of the certificate code against direct, slow versions of plan v2 Equations (1) to (3), (7), (12) to (14),
(16), (20) and (21), and of the synthetic rounds and Monte Carlo checks. Run: python -m pytest -q tests/test_certify.py"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import certify as cf  # noqa: E402
import mcheck  # noqa: E402
import synth  # noqa: E402

PROTOCOL = {"tau_p": 0.3, "tau_c": 0.3, "tau_n": 0.1, "Q": 3, "c_min": 0.05, "c_low": 0.001, "alpha": 0.1, "beta": 0.1,
            "gamma": 0.1, "n_audit": 100, "triage_share": 0.10, "n_check": 200}


# ----------------------------------------------------------------------------- direct versions of the equations
def direct_evalues(sp, sc, null, level, tilde=0.9):
    """Equations (12) to (14), one frame and one threshold at a time."""
    M, Q = sp.shape; m = M * Q; n = sc.size
    values = sorted(set(sp[np.isfinite(sp)].tolist()) | set(sc[np.isfinite(sc)].tolist())) + [np.inf]
    e = np.zeros((M, Q))
    for j in range(M):
        others = np.delete(sp, j, axis=0).ravel()
        T = None
        for t in values:
            V = int(((sc < t) & null).sum()); R = int((others < t).sum())
            if (1.0 + V) / max(1, R) * (m / (n + 1.0)) <= tilde * level:
                T = t
        if T is not None:
            e[j] = (n + 1.0) * (sp[j] < T) / (1.0 + int(((sc < T) & null).sum()))
    return e


def direct_ebh(e, level):
    flat = sorted(e.ravel().tolist(), reverse=True); m = len(flat); best = 0
    for l in range(1, m + 1):
        if l * flat[l - 1] >= m / level:
            best = l
    if best == 0 or flat[best - 1] <= 0:
        return np.zeros(e.shape, bool)
    return e >= flat[best - 1]


def direct_bh(p, level):
    order = sorted(p.tolist()); M = len(order); best = 0
    for k in range(1, M + 1):
        if order[k - 1] <= level * k / M:
            best = k
    return p <= level * best / M if best else np.zeros(M, bool)


def direct_correct(iou, conf, cand_mask, gt_mask, tau):
    """Equation (1), one frame at a time."""
    N, C, D = iou.shape; Y = np.zeros((N, C), bool)
    for f in range(N):
        free = [d for d in range(D) if gt_mask[f, d]]
        for c in sorted([c for c in range(C) if cand_mask[f, c]], key=lambda c: (-conf[f, c], c)):
            if not free:
                break
            d = max(free, key=lambda d: (iou[f, c, d], -d))
            if iou[f, c, d] >= tau:
                Y[f, c] = True; free.remove(d)
    return Y


def direct_uncovered(adj, gt_mask):
    """Equation (3) by trying every assignment of drones to distinct candidates."""
    N, C, D = adj.shape; out = np.zeros(N, bool)
    for f in range(N):
        drones = [d for d in range(D) if gt_mask[f, d]]
        if not drones:
            continue
        out[f] = not any(all(adj[f, c, d] for c, d in zip(cands, drones))
                         for cands in itertools.permutations(range(C), len(drones)))
    return out


def random_scores(rng):
    M = int(rng.integers(1, 26)); Q = int(rng.integers(1, 5)); n = int(rng.integers(1, 40)); dec = int(rng.integers(1, 4))
    sp = np.round(rng.beta(0.6, 0.9, (M, Q)), dec); sp[rng.random((M, Q)) < rng.choice([0.0, 0.2, 0.6])] = np.inf
    sc = np.round(rng.beta(0.9, 0.6, n), dec); sc[rng.random(n) < 0.15] = np.inf
    return sp, sc, rng.random(n) < rng.choice([0.1, 0.5, 0.9]), float(rng.choice([0.05, 0.1, 0.2, 0.5, 0.9]))


# ----------------------------------------------------------------------------- selection steps
def test_evalues_match_direct_equations():
    rng = np.random.default_rng(1); some = 0
    for _ in range(250):
        sp, sc, null, level = random_scores(rng)
        fast = cf.lr_evalues(sp, sc, null, level); slow = direct_evalues(sp, sc, null, level)
        assert np.array_equal(fast, slow)
        some += bool((slow > 0).any())
    assert some > 50                                    # the comparison is not only between all-zero answers


def test_ebh_and_bh_match_direct_steps():
    rng = np.random.default_rng(2)
    for _ in range(300):
        sp, sc, null, level = random_scores(rng)
        e = cf.lr_evalues(sp, sc, null, level)
        assert np.array_equal(cf.ebh(e, level), direct_ebh(e, level))
        p = np.round(rng.random(int(rng.integers(1, 60))) ** 2, 2)
        assert np.array_equal(cf.bh(p, level), direct_bh(p, level))
    assert not cf.ebh(np.zeros((4, 3)), 0.1).any()
    assert not cf.bh(np.ones(7), 0.1).any()


def test_coverage_pvalues_formula():
    rng = np.random.default_rng(3)
    for _ in range(100):
        n = int(rng.integers(1, 50)); u_cal = np.round(rng.random(n), 1); z = rng.random(n) < 0.4
        u_pool = np.round(rng.random(30), 1)
        want = np.array([(1 + int(((u_cal <= u) & z).sum())) / (n + 1) for u in u_pool])
        assert np.allclose(cf.coverage_pvalues(u_pool, u_cal, z), want)
    assert np.allclose(cf.coverage_pvalues([0.3], [0.1, 0.2], [False, False]), [1 / 3])   # covered frames never count


# ----------------------------------------------------------------------------- labels and slots
def test_iou_matrix_values():
    cand = np.array([[[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]], float)
    gt = np.array([[[0, 0, 10, 10]]], float)
    assert np.allclose(cf.iou_matrix(cand, gt)[0, :, 0], [1.0, 50 / 150, 0.0])


def test_duplicate_box_is_wrong_but_touches():
    gt = np.array([[[0, 0, 10, 10]]], float); gt_mask = np.array([[True]])
    cand = np.array([[[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]]], float)
    conf = np.array([[0.6, 0.9, 0.8]]); mask = np.ones((1, 3), bool)
    iou = cf.iou_matrix(cand, gt)
    assert cf.label_correct(iou, conf, mask, gt_mask, 0.3).tolist() == [[False, True, False]]   # the more confident box wins
    assert cf.label_touch(iou, mask, gt_mask, 0.1).tolist() == [[True, True, False]]
    assert not cf.frame_uncovered(iou, mask, gt_mask, 0.3)[0]


def test_labels_match_direct_versions():
    rng = np.random.default_rng(4)
    for name in synth.SCENARIOS:
        w = synth.make_round(rng, 300, synth.scenario(name), PROTOCOL)
        iou = cf.iou_matrix(w["cand"], w["gt"])
        assert np.array_equal(w["Y"], direct_correct(iou, w["conf"], w["mask"], w["gt_mask"], PROTOCOL["tau_p"]))
        adj = (iou >= PROTOCOL["tau_c"]) & w["mask"][:, :, None] & w["gt_mask"][:, None, :]
        keep = adj.any(2).any(0)                        # drop candidate columns that never touch a drone: they cannot matter
        assert np.array_equal(w["Z"][:60], direct_uncovered(adj[:60][:, keep, :], w["gt_mask"][:60]))
        assert not (w["Y"] & ~w["W"]).any()             # tau_n <= tau_p: a correct box always touches a drone
        assert not (w["Y"] & ~w["mask"]).any() and not (w["W"] & ~w["mask"]).any()


def test_uncovered_matches_exhaustive_matching():
    rng = np.random.default_rng(5)
    for _ in range(40):
        N, C, D = 60, int(rng.integers(1, 6)), int(rng.integers(1, 4))
        iou = rng.random((N, C, D)) * (rng.random((N, C, D)) < 0.4)
        cand_mask = rng.random((N, C)) < 0.8; gt_mask = np.arange(D)[None, :] < rng.integers(0, D + 1, N)[:, None]
        adj = (iou >= 0.3) & cand_mask[:, :, None] & gt_mask[:, None, :]
        want = direct_uncovered(adj, gt_mask)
        assert np.array_equal(cf.frame_uncovered(iou, cand_mask, gt_mask, 0.3), want)
        keep = cf.HALL_MAX
        cf.HALL_MAX = 0                                 # the per-frame matching used for many ground-truth columns
        try:
            assert np.array_equal(cf.frame_uncovered(iou, cand_mask, gt_mask, 0.3), want)
        finally:
            cf.HALL_MAX = keep


def test_slots_are_top_q_in_random_order():
    rng = np.random.default_rng(6)
    conf = rng.random((200, 7)); mask = rng.random((200, 7)) < 0.5
    a = cf.make_slots(conf, mask, 3, np.random.default_rng(1)); b = cf.make_slots(conf, mask, 3, np.random.default_rng(2))
    assert a.shape == (200, 3)
    for f in range(200):
        present = [c for c in range(7) if mask[f, c]]
        top = set(sorted(present, key=lambda c: -conf[f, c])[:3])
        assert set(a[f][a[f] >= 0].tolist()) == top == set(b[f][b[f] >= 0].tolist())
        assert int((a[f] < 0).sum()) == 3 - len(top)
    assert (a != b).any()                               # the order inside a frame is random
    s = cf.slot_values(conf, a, np.inf); y = cf.slot_values(mask, a, False)
    assert np.isinf(s[a < 0]).all() and not y[a < 0].any()
    assert cf.make_slots(conf[:, :2], mask[:, :2], 3, rng).shape == (200, 3)    # fewer candidate columns than slots


def test_split_is_a_partition():
    A, T, P = cf.draw_split(1000, 100, 0.10, np.random.default_rng(7))
    assert (A.size, T.size, P.size) == (100, 100, 800)
    assert sorted(np.concatenate([A, T, P]).tolist()) == list(range(1000))


# ----------------------------------------------------------------------------- behaviour of the certificates
def one_split(name, seed, n_frames=400):
    rng = np.random.default_rng(seed)
    w = synth.make_round(rng, n_frames, synth.scenario(name), PROTOCOL)
    slots = cf.make_slots(w["conf"], w["mask"], 3, rng)
    A, T, P = cf.draw_split(n_frames, 100, 0.10, rng); star = rng.integers(0, 3, A.size)
    s = cf.slot_values(w["s"], slots, np.inf); r = cf.slot_values(w["r"], slots, np.inf)
    y = cf.slot_values(w["Y"], slots, False); t = cf.slot_values(w["W"], slots, False)
    return w, slots, A, P, star, s, r, y, t


def test_empty_slots_are_never_selected_and_floors_hold():
    floor = cf.smallest_admission(100, 0.1)
    seen = 0
    for name in ("base", "empty_slots", "ties", "no_drones"):
        for seed in range(25):
            w, slots, A, P, star, s, r, y, t = one_split(name, seed)
            pos, _ = cf.certify_positives(s[P], s[A, star], y[A, star], 0.1)
            neg, _ = cf.certify_negatives(r[P], r[A, star], t[A, star], 0.1)
            cov, _ = cf.certify_coverage(w["u"][P], w["u"][A], w["Z"][A], 0.1)
            assert not (pos & (slots[P] < 0)).any() and not (neg & (slots[P] < 0)).any()
            for chosen in (pos, neg, cov):
                share = chosen.mean()
                assert share == 0 or share >= floor - 1e-12
                seen += share > 0
    assert seen > 20


def test_selection_does_not_depend_on_pool_order():
    seen = 0
    for seed in range(12):
        w, slots, A, P, star, s, r, y, t = one_split("base", seed)
        pos, e = cf.certify_positives(s[P], s[A, star], y[A, star], 0.1)
        perm = np.random.default_rng(seed).permutation(P.size)
        pos2, e2 = cf.certify_positives(s[P][perm], s[A, star], y[A, star], 0.1)
        assert np.array_equal(pos[perm], pos2) and np.array_equal(e[perm], e2)
        seen += bool(pos.any())
    assert seen > 0


def test_audit_floor_of_equation_7():
    assert cf.audit_floor(1.0, 0.1) == 11               # fewer than 11 audited frames can admit nothing at level 0.1
    assert cf.audit_floor(1.0, 0.05) == 22
    assert cf.audit_floor(1.0 / (0.09 * 101), 0.1) == 100
    assert cf.smallest_admission(100, 0.1) == pytest.approx(1 / 10.1)


def test_verdict_rule():
    assert mcheck.verdict(0.05, 0.01, 0.1) == "within"
    assert mcheck.verdict(0.20, 0.01, 0.1) == "flagged"
    assert mcheck.verdict(0.095, 0.01, 0.1) == "not settled"


def test_working_copy_holds_and_broken_copy_shows():
    spec = {"name": "t", "scenario": "base", "n_frames": 400, "reps": 150}
    good = mcheck.run_setting({**spec, "copy": "working"}, PROTOCOL, 3)
    bad = mcheck.run_setting({**spec, "copy": "quiet_audit"}, PROTOCOL, 3)
    assert mcheck.summarise(good, "pos", 0.1, 100)["verdict"] != "flagged"
    assert mcheck.summarise(bad, "pos", 0.1, 100)["verdict"] == "flagged"
    assert mcheck.summarise(bad, "neg", 0.1, 100)["verdict"] == "flagged"
    replay = mcheck.run_setting({**spec, "copy": "working", "replay": True, "reps": 60}, PROTOCOL, 3)
    assert len(replay) == 60 and replay["pool_frames"].nunique() == 1


def test_confirm_reruns_a_failing_row_and_gate_reads_it():
    import pandas as pd
    spec = {"name": "t2", "label": "t2", "scenario": "base", "n_frames": 400, "reps": 120}
    table = mcheck.run_all([{**spec, "copy": "quiet_audit"}], PROTOCOL, 3, log=lambda *a: None)
    assert set(table["verdict"]) >= {"flagged"}
    result = mcheck.confirm(table, [{**spec, "copy": "quiet_audit"}], PROTOCOL, 3)
    assert {r["certificate"] for r in result["failed_twice"]} >= {"C1 positive labels", "C3 certified negatives"}
    good = mcheck.run_all([{**spec, "copy": "working"}], PROTOCOL, 3, log=lambda *a: None)
    clean = mcheck.confirm(good, [{**spec, "copy": "working"}], PROTOCOL, 3)
    broken = table.assign(setting="b_bird_like_triage_calibration")
    gate = mcheck.gate(good, good.iloc[:0], pd.concat([broken, table.assign(setting="b_base_sure_audit", verdict="flagged")]),
                       clean, True)
    assert gate["passed"] == (not clean["failed_twice"]) and gate["planted_bug_caught"]
    assert not mcheck.gate(good, good.iloc[:0], broken, result, True)["passed"]      # a failure seen twice fails the gate
    assert not mcheck.gate(good, good.iloc[:0], broken, clean, False)["passed"]      # as do failing code tests
