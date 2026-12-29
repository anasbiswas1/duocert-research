"""Certificates of plan v2, Section 6: labels (1) to (3), fixed slots, positive labels C1 (12) to (17), certified
negatives C3 (18) and (19), frame coverage C2 (20) to (22), and the audit floor (7). NumPy and SciPy only, CPU only.

Frames are held as padded arrays: one row per frame, a fixed number of columns, and a boolean mask that says which
entries exist. Boxes are [x1, y1, x2, y2]. A low positive score s means "probably a correct box"; a low negative score
r means "probably touches no drone"; a low coverage score u means "probably no drone without a candidate"."""
import math

import numpy as np

TILDE = 0.9        # plan v2, Equation (13): thresholds are set at 0.9 times the level, e-BH runs at the level
HALL_MAX = 10      # frames with more ground-truth columns than this use a matching per frame instead of Hall's check


# ----------------------------------------------------------------------------- labels (1) to (3)
def iou_matrix(cand, gt):
    """IoU of every candidate with every ground-truth box of the same frame. cand (N, C, 4), gt (N, D, 4) -> (N, C, D)."""
    cand = np.asarray(cand, float); gt = np.asarray(gt, float)
    x1 = np.maximum(cand[:, :, None, 0], gt[:, None, :, 0]); y1 = np.maximum(cand[:, :, None, 1], gt[:, None, :, 1])
    x2 = np.minimum(cand[:, :, None, 2], gt[:, None, :, 2]); y2 = np.minimum(cand[:, :, None, 3], gt[:, None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_c = np.clip(cand[..., 2] - cand[..., 0], 0, None) * np.clip(cand[..., 3] - cand[..., 1], 0, None)
    area_g = np.clip(gt[..., 2] - gt[..., 0], 0, None) * np.clip(gt[..., 3] - gt[..., 1], 0, None)
    union = area_c[:, :, None] + area_g[:, None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def label_correct(iou, conf, cand_mask, gt_mask, tau_p):
    """Equation (1). Candidates take drones greedily in order of falling confidence (ties: lower column first); each
    candidate takes the free drone it overlaps most, if that IoU is at least tau_p. A second box on a matched drone
    is a duplicate and gets Y = 0."""
    N, C, D = iou.shape
    Y = np.zeros((N, C), bool)
    if C == 0 or D == 0:
        return Y
    order = np.argsort(-np.where(cand_mask, conf, -np.inf), axis=1, kind="stable")
    taken = ~np.asarray(gt_mask, bool).copy()
    rows = np.arange(N)
    for rank in range(C):
        c = order[:, rank]
        v = np.where(taken, -1.0, iou[rows, c, :])
        d = v.argmax(1)
        hit = cand_mask[rows, c] & (v[rows, d] >= tau_p)
        Y[rows[hit], c[hit]] = True
        taken[rows[hit], d[hit]] = True
    return Y


def label_touch(iou, cand_mask, gt_mask, tau_n):
    """Equation (2). W = 1 when the candidate overlaps any drone with IoU at least tau_n; no matching is used."""
    return np.asarray(cand_mask, bool) & ((iou >= tau_n) & np.asarray(gt_mask, bool)[:, None, :]).any(2)


def frame_uncovered(iou, cand_mask, gt_mask, tau_c):
    """Equation (3). Z = 1 when a maximum matching between candidates and drones (edges at IoU >= tau_c) leaves a drone
    unmatched. By Hall's theorem every drone can be matched exactly when each set of drones has at least as many
    candidates next to it; the check runs over all sets of ground-truth columns."""
    cand_mask = np.asarray(cand_mask, bool); gt_mask = np.asarray(gt_mask, bool)
    adj = (iou >= tau_c) & cand_mask[:, :, None] & gt_mask[:, None, :]
    N, C, D = adj.shape
    if D > HALL_MAX:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_bipartite_matching
        out = np.zeros(N, bool)
        for i in np.nonzero(gt_mask.any(1))[0]:
            match = maximum_bipartite_matching(csr_matrix(adj[i].T.astype(np.int8)), perm_type="column")
            out[i] = int((match >= 0).sum()) < int(gt_mask[i].sum())
        return out
    covered = np.ones(N, bool)
    for bits in range(1, 1 << D):
        cols = [d for d in range(D) if bits >> d & 1]
        present = gt_mask[:, cols]
        neighbours = (adj[:, :, cols] & present[:, None, :]).any(2).sum(1)
        covered &= neighbours >= present.sum(1)
    return ~covered


# ----------------------------------------------------------------------------- fixed slots (Section 6.4)
def make_slots(conf, cand_mask, Q, rng):
    """The Q candidates with the highest confidence in each frame, stored in random order; -1 marks an empty slot.
    Constant Q and random order are two of the three conditions the positive and negative certificates need."""
    conf = np.asarray(conf, float); cand_mask = np.asarray(cand_mask, bool)
    N, C = conf.shape
    if C < Q:
        conf = np.concatenate([conf, np.zeros((N, Q - C))], axis=1)
        cand_mask = np.concatenate([cand_mask, np.zeros((N, Q - C), bool)], axis=1)
    top = np.argsort(-np.where(cand_mask, conf, -np.inf), axis=1, kind="stable")[:, :Q]
    idx = np.where(np.take_along_axis(cand_mask, top, 1), top, -1)
    return np.take_along_axis(idx, np.argsort(rng.random((N, Q)), axis=1), 1)


def slot_values(values, slots, empty):
    """Values of the candidates held in the slots; an empty slot gets `empty` (+inf for scores, 0 for labels)."""
    values = np.asarray(values)
    out = np.take_along_axis(values, np.clip(slots, 0, None), 1).astype(np.result_type(values.dtype, type(empty)))
    out[slots < 0] = empty
    return out


def draw_split(n_frames, n_audit, triage_share, rng):
    """Section 6.2. A uniformly random split of the round's frames into audit A, triage zone T and pool P."""
    order = rng.permutation(n_frames)
    n_tri = int(round(triage_share * n_frames))
    return order[:n_audit], order[n_audit:n_audit + n_tri], order[n_audit + n_tri:]


# ----------------------------------------------------------------------------- C1 and C3: e-values and e-BH
def lr_evalues(score_pool, score_cal, null_cal, level, tilde=TILDE):
    """Equations (12) to (14), and (18) with the negative score. score_pool (M, Q) holds the slots of the pool
    frames (+inf for an empty slot); score_cal and null_cal hold one slot drawn at random from each audited frame and
    whether the claim under test is true for it (Y = 0 for positives, W = 1 for negatives).

    For pool frame j the estimate at threshold t counts the audited true-claim slots below t and the pool slots
    below t outside frame j. Both counts change only at score values, so the supremum in (13) is +inf or one of the
    values. With k of frame j's own slots below t, the estimate depends on j only through k; the search is therefore
    done once for each k = 0..Q and read off for every frame."""
    sp = np.asarray(score_pool, float)
    M, Q = sp.shape
    m = M * Q
    sc = np.asarray(score_cal, float)
    n = sc.size
    nulls = np.sort(sc[np.asarray(null_cal, bool) & np.isfinite(sc)])
    finite = np.isfinite(sp)
    pool_sorted = np.sort(sp[finite])
    grid = np.unique(np.concatenate([pool_sorted, nulls]))
    G = grid.size
    # threshold g = 0..G stands for t = grid[g] (g < G) or t = +inf (g = G); counts are of scores strictly below t
    R = np.concatenate([np.searchsorted(pool_sorted, grid, side="left"), [pool_sorted.size]])
    V = np.concatenate([np.searchsorted(nulls, grid, side="left"), [nulls.size]])
    k = np.arange(Q + 1)[:, None]
    fdp = (1.0 + V)[None, :] / np.maximum(1, R[None, :] - k) * (m / (n + 1.0))
    ok = fdp <= tilde * level
    last = np.maximum.accumulate(np.where(ok, np.arange(G + 1)[None, :], -1), axis=1)     # last passing threshold <= g
    pos = np.full((M, Q), G + 1)
    pos[finite] = np.searchsorted(grid, sp[finite], side="left")       # a slot is below threshold g when pos < g
    ps = np.sort(pos, axis=1)
    lo = np.concatenate([np.full((M, 1), -1), ps], axis=1)             # k own slots are below t for g in (lo_k, hi_k]
    hi = np.minimum(np.concatenate([ps, np.full((M, 1), G)], axis=1), G)
    cand = last[np.arange(Q + 1)[None, :], hi]
    g = np.where(cand > lo, cand, -1).max(1)
    e = np.zeros((M, Q))
    has = g >= 0
    e[has] = (n + 1.0) * (pos[has] < g[has, None]) / (1.0 + V[g[has]])[:, None]
    return e


def ebh(e, level):
    """Equation (16). The e-BH step of Wang and Ramdas (2022) on all pool slots at once."""
    e = np.asarray(e, float)
    flat = np.sort(e.ravel())[::-1]
    m = flat.size
    passing = np.nonzero(np.arange(1, m + 1) * flat >= m / level)[0]
    if passing.size == 0 or flat[passing[-1]] <= 0:
        return np.zeros(e.shape, bool)
    return e >= flat[passing[-1]]


def certify_positives(s_pool, s_cal, y_cal, alpha):
    """C1. Admitted positive labels: expected share of wrong boxes among them at most alpha (17)."""
    e = lr_evalues(s_pool, s_cal, np.asarray(y_cal) == 0, alpha)
    return ebh(e, alpha), e


def certify_negatives(r_pool, r_cal, w_cal, gamma):
    """C3. Certified negatives: expected share that touch a drone at most gamma (19)."""
    e = lr_evalues(r_pool, r_cal, np.asarray(w_cal) == 1, gamma)
    return ebh(e, gamma), e


# ----------------------------------------------------------------------------- C2: coverage p-values and BH
def coverage_pvalues(u_pool, u_cal, z_cal):
    """Equation (20). Covered audited frames never count against a pool frame; ties count against it."""
    u_cal = np.asarray(u_cal, float)
    nulls = np.sort(u_cal[np.asarray(z_cal, bool)])
    return (1.0 + np.searchsorted(nulls, np.asarray(u_pool, float), side="right")) / (u_cal.size + 1.0)


def bh(p, level):
    """Equation (21). The Benjamini and Hochberg step over the pool frames."""
    p = np.asarray(p, float)
    M = p.size
    passing = np.nonzero(np.sort(p) <= level * np.arange(1, M + 1) / M)[0]
    if passing.size == 0:
        return np.zeros(M, bool)
    return p <= level * (passing[-1] + 1) / M


def certify_coverage(u_pool, u_cal, z_cal, beta):
    """C2. Certified-covered frames: expected share that hide an uncovered drone at most beta (22)."""
    p = coverage_pvalues(u_pool, u_cal, z_cal)
    return bh(p, beta), p


# ----------------------------------------------------------------------------- floors
def audit_floor(share, level, tilde=TILDE):
    """Equation (7). The smallest audit with which a certificate can accept a share of the slots at this level."""
    return math.ceil(1.0 / (tilde * level * share) - 1e-12) - 1


def smallest_admission(n_audit, level):
    """The smallest non-empty share of units that the selection step can return: an e-value is at most n_A + 1 and a
    p-value at least 1 / (n_A + 1), so e-BH and BH both need a share of at least 1 / (level (n_A + 1))."""
    return 1.0 / (level * (n_audit + 1.0))


def realised(selected, wrong):
    """Share of wrong units among the selected ones (0 when nothing is selected), and the number selected."""
    selected = np.asarray(selected, bool)
    n = int(selected.sum())
    return (float((selected & np.asarray(wrong, bool)).sum()) / n if n else 0.0), n
