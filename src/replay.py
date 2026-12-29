"""Level 2 audit replay (experiment plan, Section 4.4, Algorithm 1). The detector's outputs for one round are fixed; the
secret split is redrawn many times, each redraw refits the scorers on its own triage decisions and recomputes the
certificates, and the realised error of every certificate is measured on the hidden labels.

Copies of the procedure:
- working: as designed (rounds.certify_round).
- triage_calibration (broken copy K1): C1 and C3 are calibrated on the triage decisions, the data the scorers were
  fitted on, instead of the audit.
- confident_audit (broken copy K1): the audit takes the frames where the detector is most sure (highest top
  confidence) instead of a random draw.
- confidence_scorer (ablation): raw detector confidence in place of the learned scorers.
- box_bh (ablation): C1 by box-level conformal p-values and the Benjamini and Hochberg step, every candidate of the
  audited frames used as a calibration box (boxes treated as independent), in place of one slot per frame and e-BH.
- operator_mistakes (ablation): 5 in 100 audited drones are missed by the operator and 5 in 100 triage decisions are
  replaced by another decision; error is still measured on the true labels.
Parameter changes (Q, audit size, levels, IoU) are passed in the protocol."""
from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import candidates as cd
import certify as cf
import scorers as sc

COPIES = ("working", "triage_calibration", "confident_audit", "confidence_scorer", "box_bh", "operator_mistakes")
Z95 = 1.645


def _audit_labels_with_misses(world: dict, A: np.ndarray, prot: dict, rng, miss: float) -> tuple:
    """Labels Y, W, Z of the audited frames as the operator sees them when each drone is missed with probability miss."""
    gt_mask = world["gt_mask"][A] & (rng.random(world["gt_mask"][A].shape) >= miss)
    arr = {"cand": world["cand"][A], "conf": world["conf"][A], "mask": world["mask"][A], "gt": world["gt"][A],
           "gt_mask": gt_mask}
    lab = cd.labels(arr, prot["tau_p"], prot["tau_n"], prot["tau_c"])
    return lab["Y"], lab["W"], lab["Z"]


def draw(world: dict, X: np.ndarray, prot: dict, rng, fit_seed: int, copy: str = "working",
         certs: tuple = ("c1", "c2", "c3")) -> dict:
    """One redraw. Returns the realised error, number admitted, admitted share and power of each certificate."""
    assert copy in COPIES
    N, C = world["conf"].shape
    Q = prot["Q"]
    if copy == "confident_audit":
        top = np.where(world["mask"], world["conf"], 0).max(1)
        A = np.argsort(-top, kind="stable")[:prot["n_audit"]]
        rest = rng.permutation(np.setdiff1d(np.arange(N), A))
        n_tri = int(round(prot["triage_share"] * N))
        T, P = rest[:n_tri], rest[n_tri:]
    else:
        A, T, P = cf.draw_split(N, prot["n_audit"], prot["triage_share"], rng)
    tri = np.zeros((N, C), bool); tri[T] = True
    tri &= world["mask"]
    ti, tj = np.nonzero(tri)
    pick = sc.most_uncertain(world["conf"][ti, tj], prot["n_check"], rng)
    ti, tj = ti[pick], tj[pick]
    dec = sc.operator(world["Y"][ti, tj], world["W"][ti, tj])
    if copy == "operator_mistakes":
        flip = rng.random(len(dec)) < 0.05
        dec = np.where(flip, (dec + rng.integers(1, 3, len(dec))) % 3, dec)
    if copy == "confidence_scorer":
        s, r = 1.0 - world["conf"], world["conf"].copy()
    else:
        Xtr = X[ti, tj]
        q_cor, q_tch = sc.fit(Xtr, dec == 2, fit_seed), sc.fit(Xtr, dec >= 1, fit_seed + 1)
        live = world["mask"]                             # only real candidates are scored; padded places are never selected
        s, r = np.full((N, C), np.inf), np.full((N, C), np.inf)
        s[live] = 1.0 - q_cor.predict_proba(X[live])[:, 1]
        r[live] = q_tch.predict_proba(X[live])[:, 1]
    slots = cf.make_slots(world["conf"], world["mask"], Q, rng)
    present = slots >= 0
    sv = cf.slot_values(s, slots, np.inf); rv = cf.slot_values(r, slots, np.inf)
    yv = cf.slot_values(world["Y"], slots, False); wv = cf.slot_values(world["W"], slots, False)
    star = rng.integers(0, Q, A.size)
    if copy == "operator_mistakes":
        Ya, Wa, Za = _audit_labels_with_misses(world, A, prot, rng, 0.05)
        ya = cf.slot_values(Ya, slots[A], False)[np.arange(A.size), star]
        wa = cf.slot_values(Wa, slots[A], False)[np.arange(A.size), star]
    else:
        ya, wa, Za = yv[A, star], wv[A, star], world["Z"][A]
    m = max(P.size * Q, 1)
    out = {"cost": rounds_cost(dec, len(A), prot), "confirmed": int((dec == 2).sum()), "redrawn": int((dec == 1).sum()),
           "rejected": int((dec == 0).sum())}
    if "c1" in certs:
        if copy == "triage_calibration":
            cal_s = s[ti, tj]; cal_y = dec == 2
            pos, _ = cf.certify_positives(sv[P], cal_s, cal_y, prot["alpha"])
        elif copy == "box_bh":
            cal = present[A]
            cal_s, cal_null = sv[A][cal], ~yv[A][cal]
            srt = np.sort(cal_s[cal_null])
            pool = present[P]
            p = (1 + np.searchsorted(srt, sv[P][pool], side="right")) / (cal_s.size + 1)
            pos = np.zeros(present[P].shape, bool)
            pos[pool] = cf.bh(p, prot["alpha"])
        else:
            pos, _ = cf.certify_positives(sv[P], sv[A, star], ya, prot["alpha"])
        out["c1_fdp"], out["c1_n"] = cf.realised(pos, ~yv[P])
        out["c1_share"] = out["c1_n"] / m
        out["c1_power"] = float((pos & yv[P]).sum()) / max(int(yv[P].sum()), 1)
    if "c3" in certs:
        if copy == "triage_calibration":
            neg, _ = cf.certify_negatives(rv[P], r[ti, tj], dec >= 1, prot["gamma"])
        else:
            neg, _ = cf.certify_negatives(rv[P], rv[A, star], wa, prot["gamma"])
        clean = present[P] & ~wv[P]
        out["c3_fdp"], out["c3_n"] = cf.realised(neg, wv[P])
        out["c3_share"] = out["c3_n"] / m
        out["c3_power"] = float((neg & clean).sum()) / max(int(clean.sum()), 1)
    if "c2" in certs:
        cov, _ = cf.certify_coverage(world["u"][P], world["u"][A], Za, prot["beta"])
        z = world["Z"][P]
        out["c2_fdp"], out["c2_n"] = cf.realised(cov, z)
        out["c2_share"] = out["c2_n"] / max(P.size, 1)
        out["c2_power"] = float((cov & ~z).sum()) / max(int((~z).sum()), 1)
    return out


def rounds_cost(dec, n_audit: int, prot: dict) -> float:
    c = prot.get("costs", {"c_f": 1.0, "c_v": 0.15, "c_d": 0.5})
    dec = np.asarray(dec)
    return float(c["c_f"] * n_audit + c["c_v"] * int(((dec == 2) | (dec == 0)).sum()) + c["c_d"] * int((dec == 1).sum()))


_JOB = {}


def _job_init(world, X, prot, seed, copy, certs):
    _JOB.update(world=world, X=X, prot=prot, seed=seed, copy=copy, certs=certs)


def _job_draws(ks):
    j = _JOB
    return [{"draw": k, **draw(j["world"], j["X"], j["prot"], np.random.default_rng([j["seed"], k]), j["seed"] + 10 * k,
                               j["copy"], j["certs"])} for k in ks]


def workers() -> int:
    """Worker processes for the redraws: DUOCERT_REPLAY_WORKERS if set, otherwise every CPU up to 12."""
    env = os.environ.get("DUOCERT_REPLAY_WORKERS")
    return max(1, int(env)) if env else max(1, min(12, os.cpu_count() or 1))


def replay(world: dict, X: np.ndarray, prot: dict, R: int, seed: int, copy: str = "working",
           certs: tuple = ("c1", "c2", "c3"), n_workers: int | None = None) -> pd.DataFrame:
    """R redraws; redraw k uses random generator [seed, k] and scorer seed seed + 10k. Every redraw is independent, so
    the redraws are shared out over worker processes; the rows are the same, in the same order, as one process gives."""
    n = workers() if n_workers is None else max(1, n_workers)
    n = min(n, max(1, R // 10))
    if n == 1:
        _job_init(world, X, prot, seed, copy, certs)
        return pd.DataFrame(_job_draws(range(R)))
    chunks = [list(c) for c in np.array_split(np.arange(R), 4 * n) if len(c)]
    with _hidden_main(), ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_job_init,
                                             initargs=(world, X, prot, seed, copy, certs)) as ex:
        rows = [row for part in ex.map(_job_draws, chunks) for row in part]
    return pd.DataFrame(rows)


@contextlib.contextmanager
def _hidden_main():
    """A new worker process runs the parent's main module again unless it is hidden. In a notebook the main module is
    the kernel launcher or the notebook file itself, neither of which may run again, so it is hidden while the workers
    start and put back afterwards. The workers import this module by name."""
    main = sys.modules.get("__main__")
    saved = {k: getattr(main, k) for k in ("__spec__", "__file__") if main is not None and hasattr(main, k)}
    try:
        if main is not None:
            main.__spec__ = None
            if hasattr(main, "__file__"):
                del main.__file__
        yield
    finally:
        for k, v in saved.items():
            setattr(main, k, v)


def verdict(values, level: float) -> dict:
    """Experiment plan, Section 4.8: within the level if mean + 1.645 SE <= level, flagged if mean - 1.645 SE > level,
    otherwise not settled. Also the share of single draws above the level."""
    v = np.asarray(values, float)
    F = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan")
    state = "within" if F + Z95 * se <= level else ("flagged" if F - Z95 * se > level else "not settled")
    return {"mean": F, "se": se, "upper": F + Z95 * se, "verdict": state, "share_draws_above": float((v > level).mean()),
            "draws": int(v.size)}


def summarise(table: pd.DataFrame, prot: dict, labels: dict) -> pd.DataFrame:
    """One row per certificate: the verdict on the mean realised error, admitted share and power."""
    level = {"c1": prot["alpha"], "c2": prot["beta"], "c3": prot["gamma"]}
    rows = []
    for c in ("c1", "c2", "c3"):
        if f"{c}_fdp" not in table:
            continue
        v = verdict(table[f"{c}_fdp"], level[c])
        rows.append({**labels, "certificate": c, "level": level[c], **v,
                     "mean_admitted": float(table[f"{c}_n"].mean()), "mean_share": float(table[f"{c}_share"].mean()),
                     "mean_power": float(table[f"{c}_power"].mean()),
                     "draws_admitting_nothing": float((table[f"{c}_n"] == 0).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figure (600 dpi)
def fig_validity(summary: pd.DataFrame, path, worlds: dict):
    """(a) Mean realised error of each certificate with its one-sided 95% bound, for the working copy and the two
    broken copies, against the level; (b) what the working copy admits: mean share of slots or frames, and power."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    certs = {"c1": "C1 positives", "c2": "C2 coverage", "c3": "C3 negatives"}
    keys = [(w, c) for w in worlds for c in certs if ((summary.world == w) & (summary.certificate == c)).any()]
    xs = np.arange(len(keys))
    style = {"working": ("Working copy", "#2E6DA4", "o"), "triage_calibration": ("Broken: calibrated on triage", "#D98C1F", "s"),
             "confident_audit": ("Broken: audit of the surest frames", "#6B6B6B", "^")}
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    ax = axes[0]
    for j, (copy, (name, colour, marker)) in enumerate(style.items()):
        sub = summary[summary["variant"] == copy].set_index(["world", "certificate"])
        pts = [(x, sub.loc[k]) for x, k in zip(xs, keys) if k in sub.index]
        if not pts:
            continue
        x = np.array([p[0] for p in pts]) + (j - 1) * 0.2
        m = np.array([p[1]["mean"] for p in pts]); up = np.array([p[1]["upper"] for p in pts])
        ax.errorbar(x, m, yerr=[np.zeros_like(m), up - m], fmt=marker, color=colour, ms=5, capsize=2.5, lw=0.9, label=name)
    ax.axhline(0.1, color="#222222", lw=0.8, ls=(0, (4, 2)))
    ax.text(len(keys) - 0.5, 0.103, "level 0.1", ha="right", va="bottom", fontsize=7)
    ax.set_ylabel("Mean realised error\n(bar: one-sided 95% bound)", fontsize=8.5)
    ax.set_title("(a) Realised error over redrawn secret splits", fontsize=9, color="#1F3864")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    ax.set_ylim(0, max(0.2, float(summary["upper"].max()) * 1.1))
    ax.grid(axis="y", color="#E3E6EB", lw=0.5)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax = axes[1]
    work = summary[summary["variant"] == "working"].set_index(["world", "certificate"])
    share = np.array([work.loc[k, "mean_share"] for k in keys]); power = np.array([work.loc[k, "mean_power"] for k in keys])
    ax.bar(xs - 0.18, share, width=0.34, color="#2E6DA4", label="Admitted share of slots (C1, C3) or frames (C2)")
    ax.bar(xs + 0.18, power, width=0.34, color="#9DC3E6", label="Power")
    for x, a, b in zip(xs, share, power):
        ax.text(x - 0.18, a + 0.01, f"{a:.2f}", ha="center", va="bottom", fontsize=6)
        ax.text(x + 0.18, b + 0.01, f"{b:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Working copy", fontsize=8.5)
    ax.set_title("(b) What the working copy admits", fontsize=9, color="#1F3864")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{certs[c]}\n{worlds[w]}" for w, c in keys], fontsize=6.6)
    ax.grid(axis="y", color="#E3E6EB", lw=0.5)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for a in axes:
        a.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


# ----------------------------------------------------------------------------- ablations (plan v2, Section 7.8, without training)
ABLATIONS = [("raw_confidence", "confidence_scorer", {}), ("box_level_bh", "box_bh", {}), ("operator_mistakes", "operator_mistakes", {}),
             ("Q_2", "working", {"Q": 2}), ("Q_5", "working", {"Q": 5}), ("audit_50", "working", {"n_audit": 50}),
             ("audit_200", "working", {"n_audit": 200}), ("level_0.05", "working", {"alpha": 0.05, "beta": 0.05, "gamma": 0.05}),
             ("level_0.2", "working", {"alpha": 0.2, "beta": 0.2, "gamma": 0.2}), ("iou_0.5", "working", {"tau_p": 0.5})]


def fig_ablations(table: pd.DataFrame, path, worlds: dict, order: list, names: dict):
    """(a) Mean realised error of C1, C2 and C3 under each change, with its one-sided 95% bound, against the change's
    level; (b) power of C1 under each change. One colour per round."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    xs = np.arange(len(order))
    colours = ["#2E6DA4", "#D98C1F", "#1B7837", "#6B6B6B"]
    markers = {"c1": "o", "c2": "s", "c3": "^"}
    ax = axes[0]
    for wi, (w, wname) in enumerate(worlds.items()):
        for ci, c in enumerate(("c1", "c2", "c3")):
            sub = table[(table.world == w) & (table.certificate == c)].set_index("ablation").reindex(order)
            x = xs + (wi - (len(worlds) - 1) / 2) * 0.28 + (ci - 1) * 0.07
            ax.errorbar(x, sub["mean"], yerr=[np.zeros(len(order)), (sub["upper"] - sub["mean"]).fillna(0)], fmt=markers[c],
                        color=colours[wi], ms=3.8, capsize=1.8, lw=0.7,
                        label=f"{wname}, {c.upper()}")
    lv = table.groupby("ablation")["level"].max().reindex(order)
    for x, l in zip(xs, lv):
        ax.plot([x - 0.45, x + 0.45], [l, l], color="#222222", lw=0.8, ls=(0, (4, 2)))
    ax.set_ylabel("Mean realised error\n(dashes: the level)", fontsize=8.5)
    ax.set_ylim(0, max(0.25, float(table["upper"].max()) * 1.1))
    ax.set_title("(a) Realised error under each change", fontsize=9, color="#1F3864")
    ax.legend(fontsize=6.2, frameon=False, ncol=3, loc="upper left")
    ax = axes[1]
    for wi, (w, wname) in enumerate(worlds.items()):
        sub = table[(table.world == w) & (table.certificate == "c1")].set_index("ablation").reindex(order)
        x = xs + (wi - (len(worlds) - 1) / 2) * 0.36
        ax.bar(x, sub["mean_power"], width=0.34, color=colours[wi], label=wname)
        for xx, v in zip(x, sub["mean_power"]):
            if v == v:
                ax.text(xx, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_ylabel("Power of C1", fontsize=8.5); ax.set_ylim(0, 1.05)
    ax.set_title("(b) Share of correct boxes C1 admits", fontsize=9, color="#1F3864")
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    ax.set_xticks(xs); ax.set_xticklabels([names[o] for o in order], fontsize=7)
    for a in axes:
        a.grid(axis="y", color="#E3E6EB", lw=0.5)
        for edge in ("top", "right"):
            a.spines[edge].set_visible(False)
        a.tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)
