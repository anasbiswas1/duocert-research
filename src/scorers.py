"""M2 scorers (plan v2, Section 6.3, Equations 9 and 10), the operator simulator for the triage zone, and one round of
the three certificates on real candidates with a given secret split.

Operator: in the triage zone, the n_chk candidates whose confidence is closest to 0.5 are checked. A candidate that is
a correct box (Equation 1) is confirmed, one that touches a drone without being correct (a loose box or a duplicate) is
redrawn, and one that touches no drone is rejected. The operator makes no mistakes here. q_cor learns "confirmed",
q_tch learns "confirmed or redrawn", both from the triage decisions of this split only, with gradient boosting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import candidates as cd
import certify as cf

GB = {"n_estimators": 150, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.8}


class Constant:
    """Used when the triage decisions hold one class only: every candidate gets that class's share."""

    def __init__(self, p):
        self.p = float(p)

    def predict_proba(self, X):
        X = np.asarray(X)
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def fit(X: np.ndarray, y: np.ndarray, seed: int):
    """Equation (9)."""
    y = np.asarray(y).astype(int)
    if len(y) == 0:
        return Constant(0.5)
    if y.min() == y.max():
        return Constant(y.mean())
    return GradientBoostingClassifier(random_state=seed, **GB).fit(X, y)


def operator(Y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """0 rejected, 1 redrawn, 2 confirmed."""
    return np.where(Y, 2, np.where(W, 1, 0))


def most_uncertain(conf: np.ndarray, n: int, rng) -> np.ndarray:
    """Indices of the n candidates with confidence closest to 0.5 (ties broken at random)."""
    key = np.lexsort((rng.random(len(conf)), np.abs(np.asarray(conf) - 0.5)))
    return key[:min(n, len(conf))]


def auroc(y, score) -> float:
    y = np.asarray(y).astype(int)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def run_split(world: dict, X: np.ndarray, protocol: dict, rng, seed: int) -> dict:
    """One secret split of one round: operator on the triage zone, both scorers, AUROC against raw confidence on the
    pool's slot candidates, and the three certificates.
    world: padded arrays conf, mask (N, C), Y, W (N, C), u, Z (N,). X: features (N, C, F)."""
    N, C = world["conf"].shape
    Q = protocol["Q"]
    A, T, P = cf.draw_split(N, protocol["n_audit"], protocol["triage_share"], rng)
    tri = np.zeros((N, C), bool); tri[T] = True
    tri &= world["mask"]
    ti, tj = np.nonzero(tri)
    pick = most_uncertain(world["conf"][ti, tj], protocol["n_check"], rng)
    ti, tj = ti[pick], tj[pick]
    dec = operator(world["Y"][ti, tj], world["W"][ti, tj])
    Xtr = X[ti, tj]
    q_cor, q_tch = fit(Xtr, dec == 2, seed), fit(Xtr, dec >= 1, seed + 1)
    flat = X.reshape(N * C, -1)
    s = (1.0 - q_cor.predict_proba(flat)[:, 1]).reshape(N, C)      # Equation (10)
    r = q_tch.predict_proba(flat)[:, 1].reshape(N, C)
    slots = cf.make_slots(world["conf"], world["mask"], Q, rng)
    present = slots >= 0
    sv = cf.slot_values(s, slots, np.inf); rv = cf.slot_values(r, slots, np.inf)
    cv = cf.slot_values(world["conf"], slots, 0.0)
    yv = cf.slot_values(world["Y"], slots, False); wv = cf.slot_values(world["W"], slots, False)
    out = {"checked": len(dec), "confirmed": int((dec == 2).sum()), "redrawn": int((dec == 1).sum()),
           "rejected": int((dec == 0).sum()), "pool_frames": len(P), "pool_slots_filled": float(present[P].mean())}
    pm = present[P]
    out["auroc_correct_scorer"] = auroc(yv[P][pm], -sv[P][pm])
    out["auroc_correct_confidence"] = auroc(yv[P][pm], cv[P][pm])
    out["auroc_touch_scorer"] = auroc(wv[P][pm], rv[P][pm])
    out["auroc_touch_confidence"] = auroc(wv[P][pm], cv[P][pm])
    out["auroc_uncovered_u"] = auroc(world["Z"][P], world["u"][P])
    star = rng.integers(0, Q, A.size)
    m = P.size * Q
    pos, _ = cf.certify_positives(sv[P], sv[A, star], yv[A, star], protocol["alpha"])
    out["c1_fdp"], out["c1_n"] = cf.realised(pos, ~yv[P])
    out["c1_share"] = out["c1_n"] / m
    out["c1_power"] = float((pos & yv[P]).sum()) / max(int(yv[P].sum()), 1)
    neg, _ = cf.certify_negatives(rv[P], rv[A, star], wv[A, star], protocol["gamma"])
    clean = present[P] & ~wv[P]
    out["c3_fdp"], out["c3_n"] = cf.realised(neg, wv[P])
    out["c3_share"] = out["c3_n"] / m
    out["c3_power"] = float((neg & clean).sum()) / max(int(clean.sum()), 1)
    cov, _ = cf.certify_coverage(world["u"][P], world["u"][A], world["Z"][A], protocol["beta"])
    z = world["Z"][P]
    out["c2_fdp"], out["c2_n"] = cf.realised(cov, z)
    out["c2_share"] = out["c2_n"] / P.size
    out["c2_power"] = float((cov & ~z).sum()) / max(int((~z).sum()), 1)
    out["importance_cor"] = getattr(q_cor, "feature_importances_", None)
    return out


def run_splits(world: dict, X: np.ndarray, protocol: dict, n_splits: int, seed: int, features: list) -> tuple:
    rows, imp = [], []
    for k in range(n_splits):
        res = run_split(world, X, protocol, np.random.default_rng([seed, k]), seed + 10 * k)
        vals = res.pop("importance_cor")
        if vals is not None:
            imp.append(vals)
        rows.append({"split": k, **res})
    importance = pd.DataFrame({"feature": features, "importance_correct_scorer": np.mean(imp, 0) if imp else np.nan})
    return pd.DataFrame(rows), importance


# ----------------------------------------------------------------------------- figures (600 dpi)
BLUE, ORANGE, GREEN, GREY = "#2E6DA4", "#D98C1F", "#1B7837", "#6B6B6B"


def _axes_style(ax):
    ax.grid(axis="y", color="#E3E6EB", lw=0.5)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(labelsize=8)


def fig_recall_ceiling(table: pd.DataFrame, path, c_min: float, c_low: float, Q: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(table["size_group"])
    names = {"all": "All drones", "tiny": "Tiny (< 16 px)", "small": "Small (16 to 32 px)", "medium": "Medium (>= 32 px)"}
    cols = [c for c in ("share_with_box_at_c_low", "share_with_candidate", "share_in_top_q") if c in table]
    label = {"share_with_box_at_c_low": f"Any box at confidence {c_low} or more",
             "share_with_candidate": f"A candidate (confidence {c_min} or more)",
             "share_in_top_q": f"A candidate among the {Q} most confident"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.8 / len(cols)
    for j, (c, colour) in enumerate(zip(cols, [GREY, BLUE, ORANGE])):
        xs = np.arange(len(groups)) + (j - (len(cols) - 1) / 2) * width
        vals = table[c].to_numpy(float)
        ax.bar(xs, np.nan_to_num(vals), width=width * 0.92, color=colour, label=label[c])
        for x, v in zip(xs, vals):
            ax.text(x, (0 if v != v else v) + 0.012, "n/a" if v != v else f"{v:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{names[g]}\n{int(n)} drones" for g, n in zip(groups, table["drones"])], fontsize=7.5)
    ax.set_ylabel("Share of drones with a box at IoU 0.3 or more", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    _axes_style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_auroc(splits: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = [("Correct box\n(certificate C1)", "auroc_correct_confidence", "auroc_correct_scorer"),
             ("Touches a drone\n(certificate C3)", "auroc_touch_confidence", "auroc_touch_scorer")]
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for i, (name, raw, learned) in enumerate(items):
        for j, (col, colour, lab) in enumerate(((raw, GREY, "Raw detector confidence"),
                                               (learned, BLUE, "Scorer trained on the triage zone"))):
            v = splits[col].dropna()
            ax.bar(i + (j - 0.5) * 0.36, v.mean(), width=0.33, yerr=v.std(ddof=1) if len(v) > 1 else 0, capsize=3,
                   color=colour, label=lab if i == 0 else None, error_kw={"lw": 0.8})
            ax.text(i + (j - 0.5) * 0.36, v.mean() + (v.std(ddof=1) if len(v) > 1 else 0) + 0.01, f"{v.mean():.3f}",
                    ha="center", va="bottom", fontsize=6.5)
    v = splits["auroc_uncovered_u"].dropna()
    if len(v):
        ax.bar(2, v.mean(), width=0.33, yerr=v.std(ddof=1) if len(v) > 1 else 0, capsize=3, color=GREEN,
               label="Coverage score u", error_kw={"lw": 0.8})
        ax.text(2, v.mean() + (v.std(ddof=1) if len(v) > 1 else 0) + 0.01, f"{v.mean():.3f}", ha="center", va="bottom",
                fontsize=6.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([items[0][0], items[1][0], "Uncovered frame\n(certificate C2)"], fontsize=7.5)
    ax.set_ylabel("AUROC on the pool (mean over splits)", fontsize=8.5)
    ax.set_ylim(0.4, 1.08)
    ax.axhline(0.5, color="#222222", lw=0.7, ls=(0, (4, 2)))
    _axes_style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


# ----------------------------------------------------------------------------- one round, end to end
def round_tables(ids: list, gts: pd.DataFrame, cands: pd.DataFrame, u: np.ndarray, prot: dict, n_splits: int, seed: int,
                 floor_boxes: pd.DataFrame | None = None, label: str = "") -> dict:
    """Labels, slots, recall ceiling, and the operator, scorers and certificates over n_splits secret splits."""
    arr = cd.frame_arrays(ids, cands, gts, prot["Q"])
    lab = cd.labels(arr, prot["tau_p"], prot["tau_n"], prot["tau_c"])
    floor = cd.frame_arrays(ids, floor_boxes.reset_index(drop=True), gts, prot["Q"]) if floor_boxes is not None else None
    rc = cd.recall_ceiling(arr, lab, prot["Q"], prot["tau_c"], floor)
    slots = cf.make_slots(arr["conf"], arr["mask"], prot["Q"], np.random.default_rng(seed))
    summary = {"model": label, "frames": len(ids), "drones": len(gts), "candidates": len(cands),
               "candidates_per_frame": round(len(cands) / max(len(ids), 1), 3),
               "frames_with_more_than_Q_candidates": round(float((arr["mask"].sum(1) > prot["Q"]).mean()), 3),
               "slots_filled": round(float((slots >= 0).mean()), 3),
               "slots_correct": round(float(cf.slot_values(lab["Y"], slots, False).mean()), 3),
               "slots_touching": round(float(cf.slot_values(lab["W"], slots, False).mean()), 3),
               "candidates_correct": round(float(lab["Y"][arr["mask"]].mean()), 3) if arr["mask"].any() else np.nan,
               "frames_uncovered": round(float(lab["Z"].mean()), 3),
               "frames_with_u_above_0": round(float((np.asarray(u) > 0).mean()), 3),
               "mean_stability": round(float(cands.stability.mean()), 3) if len(cands) else np.nan,
               "mean_cam_share": round(float(cands.cam_share.mean()), 3) if len(cands) else np.nan}
    X = np.zeros(arr["conf"].shape + (len(cd.FEATURES),))
    X[arr["row"], arr["col"]] = cands[cd.FEATURES].to_numpy()
    world = {"conf": arr["conf"], "mask": arr["mask"], "Y": lab["Y"], "W": lab["W"], "u": np.asarray(u), "Z": lab["Z"]}
    splits, importance = run_splits(world, X, prot, n_splits, seed, cd.FEATURES)
    return {"summary": summary, "recall": rc.assign(model=label), "splits": splits.assign(model=label),
            "importance": importance.assign(model=label)}


def fig_compare(dev_ap: pd.DataFrame, recall: pd.DataFrame, splits: pd.DataFrame, path, models: dict):
    """Two round-1 models on S1: development AP50 by size, the share of round-2 drones with a candidate, and the
    AUROC of the scorers and of the coverage score. models maps the model key to its display name."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = ["all", "tiny", "small", "medium"]
    gname = {"all": "All", "tiny": "Tiny", "small": "Small", "medium": "Medium"}
    colours = [GREY, BLUE]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5))
    width = 0.38
    for ax, (table, col, ylabel, title) in zip(axes[:2], (
            (dev_ap, "ap", "AP50 on the development frames", "Detection quality (development)"),
            (recall, "share_with_candidate", "Share of drones with a candidate", "Recall ceiling (round 2)"))):
        for j, ((key, name), colour) in enumerate(zip(models.items(), colours)):
            sub = table[table.model == key].set_index("size_group")
            vals = [float(sub.loc[g, col]) if g in sub.index else np.nan for g in groups]
            xs = np.arange(len(groups)) + (j - 0.5) * width
            ax.bar(xs, np.nan_to_num(vals), width=width * 0.92, color=colour, label=name)
            for x, v in zip(xs, vals):
                ax.text(x, (0 if v != v else v) + 0.012, "n/a" if v != v else f"{v:.2f}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(np.arange(len(groups)))
        drones = table[table.model == list(models)[0]].set_index("size_group")["drones"]
        ax.set_xticklabels([f"{gname[g]}\n{int(drones.get(g, 0))} drones" for g in groups], fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=8.5); ax.set_ylim(0, 1.1); ax.set_title(title, fontsize=9, color="#1F3864")
        _axes_style(ax)
    ax = axes[2]
    items = [("Correct box\n(scorer)", "auroc_correct_scorer"), ("Touches a drone\n(scorer)", "auroc_touch_scorer"),
             ("Uncovered frame\n(coverage score u)", "auroc_uncovered_u")]
    for j, ((key, name), colour) in enumerate(zip(models.items(), colours)):
        sub = splits[splits.model == key]
        means = [sub[c].mean() for _, c in items]
        sds = [sub[c].std(ddof=1) if sub[c].notna().sum() > 1 else 0 for _, c in items]
        xs = np.arange(len(items)) + (j - 0.5) * width
        ax.bar(xs, np.nan_to_num(means), width=width * 0.92, color=colour, yerr=np.nan_to_num(sds), capsize=2.5,
               label=name, error_kw={"lw": 0.8})
        for x, v, e in zip(xs, means, sds):
            ax.text(x, (0 if v != v else v) + np.nan_to_num(e) + 0.012, "n/a" if v != v else f"{v:.2f}", ha="center",
                    va="bottom", fontsize=6)
    ax.axhline(0.5, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(len(items) - 0.5, 0.51, "chance", ha="right", va="bottom", fontsize=6, color="#222222")
    ax.set_xticks(np.arange(len(items))); ax.set_xticklabels([n for n, _ in items], fontsize=7.5)
    ax.set_ylabel("AUROC on the pool (mean over splits)", fontsize=8.5); ax.set_ylim(0, 1.1)
    ax.set_title("Scorers and coverage score (round 2)", fontsize=9, color="#1F3864")
    _axes_style(ax)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=600)
    plt.close(fig)
