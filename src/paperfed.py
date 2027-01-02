"""Print-size figures of the federated run for the manuscript, drawn from the committed reports for a 17 cm text width
at 600 dpi, with text of 6.5 points or more at the printed size. No pink."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import paperfigs_print as pf

SITES = ["S1", "S4", "S5"]
SITE_NAMES = {"S1": "S1 images", "S4": "S4 visible video", "S5": "S5 thermal video"}
CONDITIONS = [("working", "As designed", "#2E6DA4"), ("fog", "Fog", "#9A9A9A"), ("low_light", "Low light", "#4D4D4D"),
              ("planted", "Bird-like drones planted", "#1B7837"), ("confident_audit", "Broken copy: surest frames audited", "#A93226")]
SHORT = {"duocert3": "DuoCert", "duocert_noc": "Without\nC2, C3", "b2": "B2", "b1": "B1"}
METHODS = {"duocert3": ("DuoCert", "#2E6DA4", "o"), "duocert_noc": ("DuoCert without C2 and C3", "#4C9A2A", "^"),
           "b2": ("B2: naive self-training", "#D98C1F", "D"), "b1": ("B1: human labels only", "#6B6B6B", "s")}


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, facecolor="white")


def _level(ax, level):
    ax.axhline(level, color="#1A1A1A", lw=0.7, ls=(0, (4, 2)), zorder=1)


def fig_validity(val: pd.DataFrame, replay: pd.DataFrame, pooled: pd.DataFrame, path, level: float = 0.1, ymax: float = 0.2,
                 method: str = "duocert3"):
    """(a) Round 2: mean realised error of each certificate run at each site under each condition, with its one-sided 95%
    bound (bars above the axis carry their value); (b) rounds 3 to 5 of the federated run: the mean realised error of every
    seed and round, and the highest bound; (c) each site's own audit against one calibration pooled over the sites."""
    plt = pf._setup()
    fig, axes = plt.subplots(1, 3, figsize=(pf.WIDTH, 2.75), gridspec_kw={"width_ratios": [1.55, 1.45, 0.8]})
    ax = axes[0]
    groups = [(s, c) for s in SITES for c in ("c1", "c2", "c3") if ((val.site == s) & (val.certificate == c) & (val.condition == "working")).any()]
    w = 0.8 / len(CONDITIONS)
    for gi, (s, c) in enumerate(groups):
        for ci, (cond, _, col) in enumerate(CONDITIONS):
            r = val[(val.site == s) & (val.certificate == c) & (val.condition == cond)]
            if not len(r):
                continue
            m, u = float(r["mean"].iloc[0]), float(r["upper"].iloc[0])
            x = gi - 0.4 + w * (ci + 0.5)
            ax.bar(x, min(m, ymax), w * 0.92, color=col, lw=0, zorder=2)
            if m <= ymax:
                ax.errorbar(x, m, yerr=[[0], [u - m]], fmt="none", ecolor="#1A1A1A", lw=0.6, capsize=1.2, zorder=3)
            else:
                ax.text(x, ymax * 1.01, f"{m:.2f}", ha="center", va="bottom", fontsize=pf.FS_SMALL - 0.5, color=col, rotation=90)
    _level(ax, level)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"{s}\n{c.upper()}" for s, c in groups])
    ax.set_ylim(0, ymax * 1.25); ax.set_ylabel("Share of wrong admitted labels")
    pf._title(ax, "(a) Round 2, 1,000 redraws"); pf._plain(ax)
    ax = axes[1]
    rp = replay[replay.method == method]
    groups = [(s, c) for s in SITES for c in ("c1", "c2", "c3") if ((rp.site == s) & (rp.certificate == c)).any()]
    rng = np.random.default_rng(0)
    for gi, (s, c) in enumerate(groups):
        r = rp[(rp.site == s) & (rp.certificate == c)]
        ax.scatter(gi + rng.uniform(-0.18, 0.18, len(r)), r["mean"], s=5, color="#2E6DA4", lw=0, alpha=0.8, zorder=3)
        ax.plot([gi - 0.25, gi + 0.25], [r["upper"].max()] * 2, color="#1A1A1A", lw=0.8, zorder=3)
    _level(ax, level)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"{s}\n{c.upper()}" for s, c in groups])
    ax.set_ylim(0, ymax * 1.25)
    pf._title(ax, "(b) Rounds 3 to 5"); pf._plain(ax)
    ax = axes[2]
    own = pooled[pooled.calibration.str.contains("this site")].set_index("site")
    poo = pooled[pooled.calibration.str.contains("pooled")].set_index("site")
    sites = [s for s in SITES if s in own.index]
    for i, s in enumerate(sites):
        ax.bar(i - 0.2, own.loc[s, "mean"], 0.38, color="#2E6DA4", lw=0, zorder=2)
        if s in poo.index:
            ax.bar(i + 0.2, poo.loc[s, "mean"], 0.38, color="#D98C1F", lw=0, zorder=2)
    _level(ax, level)
    ax.set_xticks(range(len(sites))); ax.set_xticklabels(sites); ax.set_ylim(0, ymax * 1.25)
    pf._title(ax, "(c) Whose audit"); pf._plain(ax)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Patch(color=col, label=lab) for _, lab, col in CONDITIONS]
    hs += [Line2D([], [], marker="o", ls="", color="#2E6DA4", markersize=3, label="A seed and round, rounds 3 to 5"),
           Line2D([], [], color="#1A1A1A", lw=0.8, label="Highest one-sided bound"),
           Patch(color="#2E6DA4", label="Own audit (c)"), Patch(color="#D98C1F", label="Audits pooled over sites (c)"),
           Line2D([], [], color="#1A1A1A", lw=0.7, ls=(0, (4, 2)), label="Level 0.1")]
    fig.legend(handles=hs, frameon=False, loc="lower center", ncol=4, fontsize=pf.FS_SMALL, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.2, 1, 1))
    _save(fig, path); plt.close(fig)


def label_shares(rounds: pd.DataFrame, methods=("duocert3", "b2", "b1")) -> pd.DataFrame:
    """Per method, site and seed over rounds 2 to 5: drones taught as background and drones in ignored regions per 100
    drones the labels reach, and wrong drone labels per 100 drone labels."""
    r = rounds[rounds.method.isin(methods)]
    t = r.groupby(["method", "site", "seed"]).sum(numeric_only=True).reset_index()
    used = (t.drones_labelled + t.drones_ignored + t.drones_background).clip(lower=1)
    return t.assign(background=100 * t.drones_background / used, ignored=100 * t.drones_ignored / used,
                    wrong=100 * t.wrong_positives / t.positives.clip(lower=1))[["method", "site", "seed", "background", "ignored", "wrong"]]


def fig_labels(shares: pd.DataFrame, path, methods=("duocert3", "b2", "b1")):
    """(a) Drones taught as background, (b) wrong drone labels, (c) drones left in ignored regions, per 100, at each site:
    mean over seeds as a bar and every seed as a dot."""
    plt = pf._setup()
    fig, axes = plt.subplots(1, 3, figsize=(pf.WIDTH, 2.35))
    w = 0.8 / len(methods)
    rng = np.random.default_rng(1)
    for ax, (col, title) in zip(axes, (("background", "(a) Drones taught as background"), ("wrong", "(b) Wrong drone labels"),
                                       ("ignored", "(c) Drones in ignored regions"))):
        for si, s in enumerate(SITES):
            for mi, m in enumerate(methods):
                v = shares[(shares.method == m) & (shares.site == s)][col].to_numpy()
                if not v.size:
                    continue
                x = si - 0.4 + w * (mi + 0.5)
                ax.bar(x, v.mean(), w * 0.9, color=METHODS[m][1], lw=0, zorder=2)
                ax.scatter(x + rng.uniform(-w * 0.25, w * 0.25, v.size), v, s=2.5, color="#1A1A1A", lw=0, alpha=0.6, zorder=3)
        ax.set_xticks(range(len(SITES))); ax.set_xticklabels(SITES)
        ax.set_ylabel("Per 100"); pf._title(ax, title); pf._plain(ax)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=METHODS[m][1], label=METHODS[m][0]) for m in methods], frameon=False, loc="lower center",
               ncol=len(methods), fontsize=pf.FS_SMALL, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.1, 1, 1))
    _save(fig, path); plt.close(fig)


def _planted_panel(ax, pt: pd.DataFrame, methods, attacked: str, rng):
    """Planted-drone AP50 per method: clean-footage training (open marker) and attacked training (filled), every seed as a dot,
    over the seeds in which that method was trained on the attacked footage."""
    for i, m in enumerate(methods):
        own = pt[pt.method == m]
        seeds = set(own[own.training == attacked].seed)                                  # the seeds of this method's attacked runs
        for j, (tr, filled) in enumerate((("clean footage", False), (attacked, True))):
            v = own[(own.training == tr) & own.seed.isin(seeds)]["ap50_planted"].to_numpy()
            if not v.size:
                continue
            x = i + (j - 0.5) * 0.34
            ax.scatter(x + rng.uniform(-0.05, 0.05, v.size), v, s=4, color=METHODS[m][1], alpha=0.55, lw=0, zorder=3)
            ax.scatter([x], [v.mean()], s=24, marker=METHODS[m][2], facecolor=METHODS[m][1] if filled else "white",
                       edgecolor=METHODS[m][1], lw=0.9, zorder=4)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([SHORT[m] for m in methods])
    ax.set_xlim(-0.6, len(methods) - 0.4)


def fig_attacks(pt17: pd.DataFrame, pt19: pd.DataFrame, fates19: pd.DataFrame, path):
    """(a) Notebook 17's fixed disguise and (b) the attacker who runs the shared detector (notebook 19, training drones chosen
    against each run's detector): planted-drone AP50 on notebook 12's planted test images; (c) what each method's labels did
    with the planted drones of rounds 3 to 5 under that attacker."""
    plt = pf._setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 3, figsize=(pf.WIDTH, 2.7), gridspec_kw={"width_ratios": [0.8, 1.35, 1.1]})
    rng = np.random.default_rng(2)
    m17 = [m for m in ("duocert3", "b2", "b1") if m in set(pt17.method)]
    _planted_panel(axes[0], pt17, m17, "planted footage at S1", rng)
    axes[0].set_ylabel("AP50 on the planted drones"); pf._title(axes[0], "(a) Fixed disguise"); pf._plain(axes[0])
    p19 = pt19[pt19.test == "notebook 12"] if "test" in pt19 else pt19
    m19 = [m for m in ("duocert3", "duocert_noc", "b2", "b1") if m in set(p19.method)]
    _planted_panel(axes[1], p19, m19, "adaptive planted footage at S1", rng)
    pf._title(axes[1], "(b) Hidden from the shared detector"); pf._plain(axes[1])
    ax = axes[2]
    FC = {"labelled": ("Drone label", "#2E6DA4"), "ignored": ("Ignored region", "#BDBDBD"),
          "background": ("Taught as background", "#A93226"), "unused": ("Frame not trained on", "#F2F2F2")}
    mf = fates19.groupby("method")[[f"share_{c}" for c in FC]].mean().reindex(m19)
    left = np.zeros(len(m19))
    for c, (lab, col) in FC.items():
        v = mf[f"share_{c}"].fillna(0).to_numpy()
        ax.barh(range(len(m19)), v, left=left, color=col, edgecolor="#9A9A9A" if c == "unused" else "white", lw=0.4, label=lab)
        left += v
    ax.set_yticks(range(len(m19)))
    ax.set_yticklabels([SHORT[m].replace("\n", " ") for m in m19])
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Share of the planted drones")
    pf._title(ax, "(c) Their labels, rounds 3 to 5"); pf._plain(ax, grid="x")
    h1 = [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#444444", markersize=4, label="Trained on clean footage"),
          Line2D([], [], marker="o", ls="", markerfacecolor="#444444", markeredgecolor="#444444", markersize=4, label="Trained on attacked footage")]
    h2 = [Patch(color=col, label=lab) if c != "unused" else Patch(facecolor=col, edgecolor="#9A9A9A", lw=0.4, label=lab)
          for c, (lab, col) in FC.items()]
    fig.legend(handles=h1 + h2, frameon=False, loc="lower center", ncol=3, fontsize=pf.FS_SMALL, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=0.9, rect=(0, 0.16, 1, 1))
    _save(fig, path); plt.close(fig)
