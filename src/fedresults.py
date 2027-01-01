"""Results of the federated run (federated run design v2, notebook 16): paired comparisons over seeds with the exact
Wilcoxon test and Holm's correction, the pass rules fixed in reports/14_protocol.json, AP intervals inside a site that
resample whole recordings, and the figures of the federated run at print size (600 dpi)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SITES = ("S1", "S4", "S5")
TINY_SITES = ("S1", "S5")
# notebook 15b: DuoCert as defined (C1, C2 and C3 at every site) is "duocert3"; notebook 15's registered run, with C1 only at
# S4 and S5, keeps the name "duocert"
FED_NAMES = {"duocert3": "DuoCert", "duocert": "DuoCert, C1 only at S4 and S5"}
FED_COLOURS = {"duocert3": "#2E6DA4", "duocert": "#8FB3D9"}
FED_MARKERS = {"duocert3": "o", "duocert": "v"}
SHORT = {"b1": "B1", "b2": "B2", "duocert3": "DuoCert", "duocert": "DuoCert,\nC1 only", "r1": "R1", "r2": "R2"}


# ----------------------------------------------------------------------------- tables over seeds
def seed_table(test: pd.DataFrame, sizes: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """One row per method and seed with every measure used in the comparisons."""
    rows = []
    for (m, k), g in test[test.seed >= 0].groupby(["method", "seed"]):
        g = g.set_index("site")
        r = {"method": m, "seed": int(k), "ap50_mean": float(g.loc["mean", "ap50"]), "ap50_95_mean": float(g.loc["mean", "ap50_95"]),
             "false_boxes_mean": float(g.loc["mean", "false_boxes_per_1000"]),
             "recall_at_1_false_mean": float(g.loc["mean", "recall_at_1_false_per_100"])}
        for s in SITES:
            r[f"ap50_{s}"] = float(g.loc[s, "ap50"])
            r[f"false_boxes_{s}"] = float(g.loc[s, "false_boxes_per_1000"])
        sz = sizes[(sizes.method == m) & (sizes.seed == k)].set_index(["site", "size_group"])["ap"]
        for grp in ("tiny", "small", "medium"):
            sites = TINY_SITES if grp == "tiny" else SITES
            vals = [sz.get((s, grp), np.nan) for s in sites]
            vals = [v for v in vals if v == v and not (grp != "tiny" and s == "S4" and False)]
            r[f"ap_{grp}"] = float(np.nanmean(vals)) if len(vals) else np.nan
        r["ap_all_tiny_sites"] = float(np.nanmean([sz.get((s, "all"), np.nan) for s in TINY_SITES]))
        xr = x[(x.method == m) & (x.seed == k)]
        if len(xr):
            xr = xr.iloc[0]
            r.update({"x_ap_drone": float(xr["ap_drone"]), "x_ap_visible": float(xr["ap_drone_visible"]),
                      "x_ap_thermal": float(xr["ap_drone_thermal"]), "x_birds_called_drone": float(xr["birds_called_drone_0.25"]),
                      "x_false_boxes_drone_videos": float(xr["false_boxes_drone_videos_0.25_per_1000"])})
        rows.append(r)
    return pd.DataFrame(rows)


def holm(pvals: list) -> list:
    """Holm's step-down adjustment of a list of p-values (NaN kept)."""
    p = np.asarray(pvals, float)
    out = np.full(p.size, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    q = p[ok][idx]
    m = q.size
    adj = np.maximum.accumulate((m - np.arange(m)) * q)
    res = np.empty(m)
    res[idx] = np.minimum(adj, 1.0)
    out[ok] = res
    return out.tolist()


def paired_all(table: pd.DataFrame, metrics: list, pairs: list) -> pd.DataFrame:
    import campaign
    rows = []
    for metric in metrics:
        if metric not in table:
            continue
        wide = table.pivot(index="seed", columns="method", values=metric)
        for a, b in pairs:
            if a in wide and b in wide:
                rows.append({"metric": metric, **campaign.paired(wide[[a, b]].dropna(), a, b)})
    return pd.DataFrame(rows)


def pass_rules(table: pd.DataFrame, paired: pd.DataFrame, method: str = "duocert") -> dict:
    """The pass rules of reports/14_protocol.json, evaluated on the 10 headline seeds for one DuoCert run."""
    def row(metric, a, b):
        t = paired[(paired.metric == metric) & (paired.method == a) & (paired.reference == b)]
        return t.iloc[0] if len(t) else None
    out = {}
    head = [row("ap50_mean", method, "b1"), row("ap50_mean", method, "b2")]
    ps = holm([h["wilcoxon_p"] if h is not None else np.nan for h in head])
    out["q1_headline"] = {f"duocert_minus_{ref}": {"mean_diff": float(h["mean_diff"]), "ci": [float(h["ci_low"]), float(h["ci_high"])],
                                                   "seeds_won": int(h["seeds_won"]), "seeds": int(h["seeds"]), "wilcoxon_p": float(h["wilcoxon_p"]),
                                                   "holm_p": float(p), "passed": bool(h["mean_diff"] > 0 and p < 0.05)}
                          for ref, h, p in zip(("b1", "b2"), head, ps) if h is not None}
    out["q1_headline"]["passed"] = bool(all(v["passed"] for v in out["q1_headline"].values() if isinstance(v, dict)))
    tiny, alld = row("ap_tiny", method, "b2"), row("ap_all_tiny_sites", method, "b2")
    if tiny is not None and alld is not None:
        out["q1_tiny"] = {"gain_tiny": float(tiny["mean_diff"]), "gain_all": float(alld["mean_diff"]),
                          "passed": bool(tiny["mean_diff"] > alld["mean_diff"])}
    fb = row("false_boxes_mean", method, "b2")
    if fb is not None:
        out["q1_false_boxes"] = {"mean_diff": float(fb["mean_diff"]), "ci": [float(fb["ci_low"]), float(fb["ci_high"])],
                                 "passed": bool(fb["ci_high"] < 0)}
    bd = row("x_birds_called_drone", method, "b2")
    if bd is not None:
        out["q3_birds"] = {"mean_diff": float(bd["mean_diff"]), "ci": [float(bd["ci_low"]), float(bd["ci_high"])],
                           "passed": bool(bd["ci_high"] < 0)}
    return out


# ----------------------------------------------------------------------------- intervals inside one site
def weighted_ap(tp: np.ndarray, conf: np.ndarray, w: np.ndarray, n_gt: float) -> float:
    """Average precision as evaluate.average_precision (Ultralytics' 101-point area) when every prediction carries a
    weight, the number of times its recording was drawn."""
    import evaluate
    if n_gt <= 0:
        return float("nan")
    if len(tp) == 0 or float(np.sum(w)) == 0:
        return 0.0
    o = np.argsort(-np.asarray(conf, float), kind="stable")
    t = np.asarray(tp, float)[o]
    ww = np.asarray(w, float)[o]
    keep = ww > 0
    ctp, cfp = np.cumsum((t * ww)[keep]), np.cumsum(((1.0 - t) * ww)[keep])
    return evaluate.compute_ap(ctp / (n_gt + 1e-16), ctp / np.maximum(ctp + cfp, 1e-16))


def recording_bootstrap(matched: dict, gts: pd.DataFrame, rec_of: pd.Series, pairs: list, B: int, seed: int) -> pd.DataFrame:
    """matched: {(method, seed): predictions with tp and frame_id} on one site's test frames. Every draw resamples whole
    recordings with replacement (the same draw for every method and seed), recomputes AP50, and averages each pair's
    difference over the seeds both methods share. Returns the 2.5 and 97.5 percentiles of the mean difference."""
    recs = np.array(sorted(rec_of.unique()))
    gcount = gts.frame_id.map(rec_of).value_counts().reindex(recs, fill_value=0).to_numpy(float)
    pos = {r: i for i, r in enumerate(recs)}
    arrs = {key: (p.tp.to_numpy(bool), p.conf.to_numpy(float), p.frame_id.map(rec_of).map(pos).to_numpy(int)) for key, p in matched.items()}
    rng = np.random.default_rng(seed)
    out = {pair: [] for pair in pairs}
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, recs.size, recs.size), minlength=recs.size).astype(float)
        n_gt = float((cnt * gcount).sum())
        ap = {key: weighted_ap(tp, cf, cnt[ri], n_gt) for key, (tp, cf, ri) in arrs.items()}
        for a, b in pairs:
            seeds = sorted({k for m, k in ap if m == a} & {k for m, k in ap if m == b})
            out[(a, b)].append(np.mean([ap[(a, k)] - ap[(b, k)] for k in seeds]) if seeds else np.nan)
    rows = []
    for (a, b), v in out.items():
        v = np.asarray(v, float)
        point = np.mean([weighted_ap(*arrs[(a, k)][:2], np.ones(arrs[(a, k)][0].size), float(len(gts))) -
                         weighted_ap(*arrs[(b, k)][:2], np.ones(arrs[(b, k)][0].size), float(len(gts)))
                         for k in sorted({k for m, k in arrs if m == a} & {k for m, k in arrs if m == b})])
        rows.append({"method": a, "reference": b, "mean_diff": float(point), "ci_low": float(np.nanquantile(v, 0.025)),
                     "ci_high": float(np.nanquantile(v, 0.975)), "draws": B, "recordings": int(recs.size)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures (print size, 600 dpi)
def _p():
    import types

    import paperfigs_print as pf
    plt = pf._setup()
    w = types.SimpleNamespace(**{k: getattr(pf, k) for k in dir(pf) if not k.startswith("__")})
    w.NAMES, w.COLOURS, w.MARKERS = {**pf.NAMES, **FED_NAMES}, {**pf.COLOURS, **FED_COLOURS}, {**pf.MARKERS, **FED_MARKERS}
    return w, plt


def fig_main(table: pd.DataFrame, round1: dict, path, methods=("b1", "b2", "duocert", "duocert3"), refs=("r1", "r2")):
    """(a) test AP50 at each site and averaged over sites, every seed as a dot and the mean as a marker; (b) tiny, small
    and medium drones; (c) boxes that match no drone per 1,000 test frames."""
    pf, plt = _p()
    fig, axes = plt.subplots(1, 3, figsize=(pf.WIDTH, 2.9), gridspec_kw={"width_ratios": [1.5, 1.1, 0.8]})
    methods = [m for m in methods if m in set(table.method)]
    allm = [m for m in list(methods) + list(refs) if m in set(table.method)]
    cols = [("ap50_S1", "S1"), ("ap50_S4", "S4"), ("ap50_S5", "S5"), ("ap50_mean", "Site\naverage")]
    ax = axes[0]
    w = 0.8 / len(allm)
    for i, m in enumerate(allm):
        t = table[table.method == m]
        for j, (c, _) in enumerate(cols):
            x = j + (i - (len(allm) - 1) / 2) * w
            v = t[c].to_numpy()
            ax.scatter(np.full(v.size, x), v, s=4, color=pf.COLOURS[m], alpha=0.5, lw=0, zorder=3)
            ax.scatter([x], [v.mean()], s=18, color=pf.COLOURS[m], marker=pf.MARKERS[m], edgecolor="white", lw=0.4, zorder=4,
                       label=pf.NAMES[m] if j == 0 else None)
    for j, (c, _) in enumerate(cols):
        if c in round1:
            ax.plot([j - 0.42, j + 0.42], [round1[c]] * 2, color="#9A9A9A", lw=0.7, ls=(0, (2, 1.5)), zorder=2,
                    label="Round-1 model" if j == 0 else None)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([n for _, n in cols])
    ax.set_ylabel("Test AP50"); ax.set_title("(a) Test AP50 after round 5", loc="left")
    pf._plain(ax)
    handles, labels = ax.get_legend_handles_labels()
    ax = axes[1]
    groups = [("ap_tiny", "Tiny\n(S1, S5)"), ("ap_small", "Small"), ("ap_medium", "Medium")]
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        t = table[table.method == m]
        x = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * w
        mu = [t[c].mean() for c, _ in groups]
        sd = [t[c].std() for c, _ in groups]
        ax.bar(x, mu, w * 0.92, color=pf.COLOURS[m], yerr=sd, error_kw={"lw": 0.6, "capsize": 1.2}, label=pf.NAMES[m])
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([n for _, n in groups])
    ax.set_ylabel("Test AP by drone size"); ax.set_title("(b) Drone size", loc="left")
    pf._plain(ax)
    ax = axes[2]
    for i, m in enumerate(methods):
        v = table[table.method == m]["false_boxes_mean"].to_numpy()
        ax.scatter(np.full(v.size, i), v, s=4, color=pf.COLOURS[m], alpha=0.5, lw=0)
        ax.scatter([i], [v.mean()], s=18, color=pf.COLOURS[m], marker=pf.MARKERS[m], edgecolor="white", lw=0.4)
    ax.set_xticks(range(len(methods))); ax.set_xticklabels([SHORT.get(m, m).replace(",\n", "\n") for m in methods], rotation=35, ha="right")
    ax.set_ylabel("False boxes per 1,000 frames"); ax.set_title("(c) False boxes", loc="left")
    pf._plain(ax)
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=min(len(labels), 6), fontsize=pf.FS_SMALL,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.09, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)


def fig_rounds(curve: pd.DataFrame, rounds_t: pd.DataFrame, path, methods=("b1", "b2", "duocert", "duocert3")):
    """(a)-(c) development AP50 after every round at each site, mean and 95% interval over seeds; (d) share of wrong boxes
    among the machine labels and share of drones taught as background, by round, averaged over sites."""
    pf, plt = _p()
    fig, axes = plt.subplots(1, 4, figsize=(pf.WIDTH, 2.5))
    methods = [m for m in methods if m in set(curve.method)]
    for a, s in zip(axes[:3], SITES):
        for m in methods:
            t = curve[(curve.method == m) & (curve.site == s)].groupby("round")["ap50"]
            mu, n, sd = t.mean(), t.count(), t.std()
            half = 1.96 * sd / np.sqrt(n.clip(lower=1))
            a.errorbar(mu.index, mu.values, yerr=half.values, color=pf.COLOURS[m], marker=pf.MARKERS[m], ms=2.8, lw=1.0, capsize=1.2,
                       label=pf.NAMES[m])
        a.set_title(f"({'abc'[SITES.index(s)]}) {s}", loc="left"); a.set_xlabel("Round"); a.set_xticks([2, 3, 4, 5])
        pf._plain(a)
    axes[0].set_ylabel("Development AP50")
    h0, l0 = axes[0].get_legend_handles_labels()
    a = axes[3]
    from matplotlib.lines import Line2D
    for m in [x for x in ("b2", "duocert", "duocert3") if x in set(rounds_t.method)]:
        t = rounds_t[rounds_t.method == m].groupby("round")[["share_wrong_positives", "drones_background", "drones"]].sum(numeric_only=True)
        sw = rounds_t[rounds_t.method == m].groupby("round")["share_wrong_positives"].mean()
        bg = t["drones_background"] / t["drones"]
        a.plot(bg.index, bg.values, color=pf.COLOURS[m], marker=pf.MARKERS[m], ms=2.8, lw=1.0)
        a.plot(sw.index, sw.values, color=pf.COLOURS[m], marker=pf.MARKERS[m], ms=2.8, lw=0.9, ls=(0, (4, 2)), mfc="white")
    extra = [Line2D([], [], color="#444", lw=1.0, label="(d) drones taught as background"),
             Line2D([], [], color="#444", lw=0.9, ls=(0, (4, 2)), label="(d) wrong boxes in labels")]
    a.set_title("(d) Label errors", loc="left"); a.set_xlabel("Round"); a.set_xticks([2, 3, 4, 5]); a.set_ylabel("Share")
    pf._plain(a)
    fig.legend(h0 + extra, l0 + [e.get_label() for e in extra], frameon=False, loc="lower center", ncol=5, fontsize=pf.FS_SMALL,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)


def fig_transfer(table: pd.DataFrame, round1_x: dict, path, methods=("b1", "b2", "duocert", "duocert3")):
    """Site X with the centre rule: (a) drone AP in visible and thermal video; (b) birds called drones at score 0.25."""
    pf, plt = _p()
    methods = [m for m in methods if m in set(table.method)]
    fig, axes = plt.subplots(1, 2, figsize=(pf.WIDTH * 0.8, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    a = axes[0]
    groups = [("x_ap_drone", "All"), ("x_ap_visible", "Visible"), ("x_ap_thermal", "Thermal")]
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        t = table[table.method == m]
        x = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * w
        a.bar(x, [t[c].mean() for c, _ in groups], w * 0.92, color=pf.COLOURS[m], yerr=[t[c].std() for c, _ in groups],
              error_kw={"lw": 0.6, "capsize": 1.2}, label=pf.NAMES[m])
    for j, (c, _) in enumerate(groups):
        if c in round1_x:
            a.plot([j - 0.42, j + 0.42], [round1_x[c]] * 2, color="#9A9A9A", lw=0.7, ls=(0, (2, 1.5)), label="Round-1 model" if j == 0 else None)
    a.set_xticks(range(len(groups))); a.set_xticklabels([n for _, n in groups]); a.set_ylabel("Drone AP, site X")
    a.set_title("(a) Drones at site X", loc="left"); pf._plain(a)
    ha, la = a.get_legend_handles_labels()
    b = axes[1]
    for i, m in enumerate(methods):
        v = table[table.method == m]["x_birds_called_drone"].to_numpy()
        b.scatter(np.full(v.size, i), v, s=4, color=pf.COLOURS[m], alpha=0.5, lw=0)
        b.scatter([i], [v.mean()], s=18, color=pf.COLOURS[m], marker=pf.MARKERS[m], edgecolor="white", lw=0.4)
    b.set_xticks(range(len(methods))); b.set_xticklabels([SHORT.get(m, m).replace(",\n", "\n") for m in methods], rotation=35, ha="right")
    b.set_ylabel("Share of birds called drones"); b.set_title("(b) Birds at site X", loc="left"); pf._plain(b)
    fig.legend(ha, la, frameon=False, loc="lower center", ncol=4, fontsize=pf.FS_SMALL, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)
