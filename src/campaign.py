"""The main experiment over rounds 2 to 5 (plan v2, Section 7.7, Stage 3, on one site): the random generators of every
round, the detector boxes B2 needs, the paired comparison over seeds (Section 7.9) and the figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- random generators (frozen configuration)
def split_rng(base: int, k: int, r: int):
    return np.random.default_rng([base + 3, k] if r == 2 else [base + 3, k, r])


def fit_seed(base: int, k: int, r: int) -> int:
    return base + 3 + 10 * k + 1000 * (r - 2)


def b1_rng(base: int, k: int, r: int):
    return np.random.default_rng([base + 5, k] if r == 2 else [base + 5, k, r])


def sample_rng(base: int, k: int, r: int):
    return np.random.default_rng([base + 7, k, r])


def train_seed(k: int, r: int) -> int:
    return 1000 * k + 200 + r


# ----------------------------------------------------------------------------- detector boxes for B2
def base_boxes(model_path, paths: list, ids: list, cand_dir, imgsz: int, conf: float, batch: int, device) -> pd.DataFrame:
    """The detector's boxes at confidence conf or more (NMS IoU 0.7, at most 300), cached with the model's weight hash
    in the same file layout as candidates.build_round, so either function can read the other's run."""
    from ultralytics import YOLO

    import candidates as cd
    import train
    cand_dir = Path(cand_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)
    pq, meta = cand_dir / "base.parquet", cand_dir / "base.json"
    want = {"state_hash": train.load_state(model_path)[1]["state_hash"], "imgsz": imgsz, "conf": conf, "flip": False,
            "frames": len(ids)}
    if not (pq.exists() and meta.exists() and json.loads(meta.read_text()) == want):
        cd.detect(YOLO(str(model_path)), paths, ids, imgsz, conf, 0.7, 300, batch, device, False).to_parquet(pq, index=False)
        meta.write_text(json.dumps(want))
    return pd.read_parquet(pq)


# ----------------------------------------------------------------------------- paired comparison over seeds
def paired(values: pd.DataFrame, a: str, b: str, n_boot: int = 10000, seed: int = 0) -> dict:
    """values: one row per seed, one column per method. Per-seed difference a - b, its mean, a 95% bootstrap interval
    over seeds, how many seeds a wins, and the exact two-sided Wilcoxon signed-rank p-value."""
    from scipy.stats import wilcoxon
    d = (values[a] - values[b]).dropna().to_numpy(float)
    out = {"method": a, "reference": b, "seeds": int(d.size), "mean_diff": float(d.mean()) if d.size else float("nan"),
           "min_diff": float(d.min()) if d.size else float("nan"), "max_diff": float(d.max()) if d.size else float("nan"),
           "seeds_won": int((d > 0).sum())}
    if d.size >= 2:
        rng = np.random.default_rng(seed)
        boots = d[rng.integers(0, d.size, (n_boot, d.size))].mean(1)
        out["ci_low"], out["ci_high"] = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    else:
        out["ci_low"] = out["ci_high"] = float("nan")
    out["wilcoxon_p"] = float(wilcoxon(d, method="exact").pvalue) if d.size >= 1 and np.any(d != 0) else float("nan")
    return out


# ----------------------------------------------------------------------------- figures (600 dpi)
NAMES = {"b1": "B1: human labels only", "b2": "B2: naive self-training", "duocert": "DuoCert"}
COLOURS = {"b1": "#6B6B6B", "b2": "#D98C1F", "duocert": "#2E6DA4"}


def _style(ax):
    ax.grid(axis="y", color="#E3E6EB", lw=0.5)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(labelsize=8)


def fig_main(test: pd.DataFrame, test_sizes: pd.DataFrame, dev_rounds: pd.DataFrame, start: dict, path, methods: list):
    """(a) Test AP50 after round 5, one dot per seed; (b) development AP50 after each round; (c) test AP50 by drone
    size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw={"width_ratios": [0.9, 1.2, 1.2]})
    ax = axes[0]
    xs = np.arange(len(methods))
    for x, m in zip(xs, methods):
        v = test.loc[test.method == m, "ap50"].to_numpy()
        ax.bar(x, v.mean(), width=0.6, color=COLOURS[m])
        ax.scatter(np.full(v.size, x) + np.linspace(-0.13, 0.13, v.size), v, s=9, color="#1A1A1A", zorder=3)
        ax.text(x, v.max() + 0.004, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(start["test_ap50"], color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.42, start["test_ap50"] + 0.002, "round-1 model", ha="left", va="bottom", fontsize=6.5)
    lo = min(start["test_ap50"], test.ap50.min())
    ax.set_ylim(max(0, lo - 0.04), min(1, test.ap50.max() + 0.03))
    ax.set_xticks(xs); ax.set_xticklabels([NAMES[m].replace(": ", ":\n") for m in methods], fontsize=7.5)
    ax.set_ylabel("AP50 on the test frames", fontsize=8.5)
    ax.set_title("(a) Detection after round 5", fontsize=9, color="#1F3864")
    _style(ax)
    ax = axes[1]
    for m in methods:
        g = dev_rounds[dev_rounds.method == m].groupby("round")["ap50"]
        r = np.concatenate([[1], g.mean().index.to_numpy()])
        mu = np.concatenate([[start["dev_ap50"]], g.mean().to_numpy()])
        sd = np.concatenate([[0], g.std(ddof=1).fillna(0).to_numpy()])
        ax.plot(r, mu, marker="o", ms=3.5, color=COLOURS[m], lw=1.3, label=NAMES[m])
        ax.fill_between(r, mu - sd, mu + sd, color=COLOURS[m], alpha=0.15, lw=0)
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Round", fontsize=8.5)
    ax.set_ylabel("AP50 on the development frames", fontsize=8.5)
    ax.set_title("(b) Development frames after each round", fontsize=9, color="#1F3864")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    _style(ax)
    ax = axes[2]
    groups = ["tiny", "small", "medium"]
    width = 0.8 / (len(methods) + 1)
    allm = ["start"] + methods
    for j, m in enumerate(allm):
        if m == "start":
            vals = [start["test_ap50_" + g] for g in groups]
            colour, name = "#D0D0D0", "Round-1 model"
        else:
            sub = test_sizes[test_sizes.method == m]
            vals = [sub[sub.size_group == g]["ap"].mean() for g in groups]
            colour, name = COLOURS[m], NAMES[m]
        xs2 = np.arange(len(groups)) + (j - (len(allm) - 1) / 2) * width
        ax.bar(xs2, vals, width=width * 0.92, color=colour, label=name)
        for x, v in zip(xs2, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5)
    drones = test_sizes[test_sizes.method == methods[0]].groupby("size_group")["drones"].first()
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{g.capitalize()}\n{int(drones.get(g, 0))} drones" for g in groups], fontsize=7.5)
    ax.set_ylim(0, 1.08); ax.set_ylabel("AP50 on the test frames", fontsize=8.5)
    ax.set_title("(c) Test frames by drone size", fontsize=9, color="#1F3864")
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_rounds(labels: pd.DataFrame, replay_rounds: pd.DataFrame, path, methods: list):
    """(a) Share of each round's drones trained as background, (b) wrong drone labels, for every method; (c) mean
    realised error of DuoCert's certificates in each round by audit replay, with its one-sided 95% bound."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    for ax, col, title, ylab in ((axes[0], "background_share", "(a) Drones trained as background", "Share of the round's drones"),
                                 (axes[1], "wrong_positives", "(b) Wrong drone labels", "Wrong drone labels per round")):
        for m in methods:
            g = labels[labels.method == m].groupby("round")[col]
            ax.plot(g.mean().index, g.mean().to_numpy(), marker="o", ms=3.5, lw=1.3, color=COLOURS[m], label=NAMES[m])
            ax.fill_between(g.mean().index, g.min().to_numpy(), g.max().to_numpy(), color=COLOURS[m], alpha=0.15, lw=0)
        ax.set_xticks(sorted(labels["round"].unique())); ax.set_xlabel("Round", fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=8.5); ax.set_title(title, fontsize=9, color="#1F3864")
        ax.set_ylim(bottom=0)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    ax = axes[2]
    style = {"c1": ("C1 positives", "#2E6DA4", "o"), "c2": ("C2 coverage", "#1B7837", "s"), "c3": ("C3 negatives", "#6B6B6B", "^")}
    for j, (c, (name, colour, marker)) in enumerate(style.items()):
        sub = replay_rounds[replay_rounds.certificate == c].sort_values("round")
        if sub.empty:
            continue
        x = sub["round"].to_numpy() + (j - 1) * 0.12
        ax.errorbar(x, sub["mean"], yerr=[np.zeros(len(sub)), sub["upper"] - sub["mean"]], fmt=marker, color=colour, ms=4.5,
                    capsize=2.5, lw=0.9, label=name)
    ax.axhline(0.1, color="#222222", lw=0.8, ls=(0, (4, 2)))
    ax.set_xticks(sorted(replay_rounds["round"].unique())); ax.set_xlabel("Round", fontsize=8.5)
    ax.set_ylabel("Mean realised error", fontsize=8.5); ax.set_ylim(0, 0.2)
    ax.set_title("(c) DuoCert's certificates in every round", fontsize=9, color="#1F3864")
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=3)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)
