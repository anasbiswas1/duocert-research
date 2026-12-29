"""Schematic figures for the paper: the DuoCert framework for one round, and how a frame becomes training labels.
Both are drawn with matplotlib at 600 dpi."""
from __future__ import annotations

import numpy as np

BAND = {"site": "#EAF1F8", "detector": "#EEF6EC", "split": "#FBF3E4", "certify": "#F1EEF7", "train": "#F4F4F4"}
EDGE = {"site": "#2E6DA4", "detector": "#1B7837", "split": "#B9770E", "certify": "#5B4A8B", "train": "#4D4D4D"}
TEXT = "#1A1A1A"


def _box(ax, x, y, w, h, text, face, edge, size=7.2, bold=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", fc=face, ec=edge, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT, weight="bold" if bold else "normal",
            linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1, colour="#3A3A3A", style="-|>", lw=1.0, rad=0.0):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9, color=colour, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def _line(ax, xs, ys, colour, lw=1.0):
    ax.plot(xs, ys, color=colour, lw=lw, solid_capstyle="round")


def fig_framework(path):
    """The DuoCert framework for one round at one site, in five bands read as a path: footage, candidate builder
    (right to left), secret split and operator, certificates, training, and back to the detector."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12.4, 7.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    bands = [("site", 0.85, 0.135, "Footage"), ("detector", 0.675, 0.16, "M1  Candidates"),
             ("split", 0.47, 0.19, "M3  Split and operator"), ("certify", 0.245, 0.21, "Certificates"),
             ("train", 0.02, 0.21, "Training")]
    for key, y, h, name in bands:
        ax.add_patch(plt.Rectangle((0.01, y), 0.94, h, fc=BAND[key], ec="none"))
        ax.add_patch(plt.Rectangle((0.01, y), 0.028, h, fc=EDGE[key], ec="none", alpha=0.9))
        ax.text(0.024, y + h / 2, name, rotation=90, ha="center", va="center", fontsize=7.4, weight="bold", color="white")
    # band 1: planted footage, frames, detector
    _box(ax, 0.055, 0.87, 0.235, 0.07, "Planted footage (threat model):\nmay join the round before the split", "white", "#A93226")
    _box(ax, 0.35, 0.87, 0.24, 0.07, "New frames of round r\n(images, or video at 5 frames per second)", "white", EDGE["site"])
    _box(ax, 0.66, 0.87, 0.25, 0.07, "Detector of round r, f$_r$\n(YOLO11n, image size 1280)", "white", EDGE["site"])
    _arrow(ax, 0.29, 0.905, 0.35, 0.905, colour="#A93226"); _arrow(ax, 0.59, 0.905, 0.66, 0.905)
    # band 2, right to left
    _box(ax, 0.72, 0.69, 0.2, 0.1, "Candidates: the detector's\nboxes with confidence\n0.05 or more", "white", EDGE["detector"])
    _box(ax, 0.49, 0.69, 0.2, 0.1, "Features: confidence,\nstability under flip and two\nimage sizes, Eigen-CAM share", "white", EDGE["detector"])
    _box(ax, 0.26, 0.69, 0.2, 0.1, "Q = 3 slots per frame:\nthe top candidates,\nstored in random order", "white", EDGE["detector"])
    _box(ax, 0.055, 0.69, 0.175, 0.1, "Coverage score u(x):\nstrongest weak response\n(0.001 to 0.05) away\nfrom the candidates", "white", EDGE["detector"])
    _arrow(ax, 0.82, 0.87, 0.82, 0.79)
    _arrow(ax, 0.72, 0.74, 0.69, 0.74); _arrow(ax, 0.49, 0.74, 0.46, 0.74)
    _line(ax, [0.785, 0.785, 0.142], [0.87, 0.81, 0.81], EDGE["detector"], 0.9)
    _arrow(ax, 0.142, 0.81, 0.142, 0.79, colour=EDGE["detector"])
    ax.text(0.45, 0.813, "same detector run", ha="center", va="bottom", fontsize=6.6, style="italic", color=EDGE["detector"])
    # band 3: split
    _box(ax, 0.055, 0.49, 0.195, 0.115, "Audit A, 100 random frames:\nthe operator boxes every drone\n(1 frame-equivalent each)", "white", EDGE["split"])
    _box(ax, 0.29, 0.49, 0.22, 0.115, "Triage zone T, 10 in 100 frames:\nthe 200 most uncertain candidates\nconfirmed, redrawn or rejected", "white", EDGE["split"])
    _box(ax, 0.55, 0.49, 0.17, 0.115, "Scorers q$_{cor}$ and q$_{tch}$,\nfitted on the triage\ndecisions only", "white", EDGE["split"])
    _box(ax, 0.76, 0.49, 0.16, 0.115, "Pool P, the rest:\nno human label;\nwhat is certified", "white", EDGE["split"])
    _line(ax, [0.36, 0.36], [0.69, 0.635], EDGE["split"], 0.9)
    _line(ax, [0.152, 0.84], [0.635, 0.635], EDGE["split"], 0.9)
    for x in (0.152, 0.4, 0.84):
        _arrow(ax, x, 0.635, x, 0.605, colour=EDGE["split"])
    ax.text(0.6, 0.638, "uniform split with a fresh secret seed, drawn after the footage is fixed", ha="center", va="bottom",
            fontsize=6.6, style="italic", color=EDGE["split"])
    _arrow(ax, 0.51, 0.5475, 0.55, 0.5475)
    # band 4: certificates with an audit bus (purple) and a scorer bus (grey)
    _box(ax, 0.055, 0.265, 0.255, 0.13, "C1  Positive labels\nconformal e-values, one random slot\nper audited frame, e-BH at level $\\alpha$:\nshare of wrong boxes $\\leq \\alpha$", "white", EDGE["certify"])
    _box(ax, 0.345, 0.265, 0.27, 0.13, "C2  Frame coverage\nconformal p-values on u(x), Benjamini\nand Hochberg step at level $\\beta$: share\nthat hides a missed drone $\\leq \\beta$", "white", EDGE["certify"])
    _box(ax, 0.65, 0.265, 0.27, 0.13, "C3  Certified negatives\nas C1 with the touch score,\ne-BH at level $\\gamma$:\nshare that touches a drone $\\leq \\gamma$", "white", EDGE["certify"])
    _line(ax, [0.152, 0.152], [0.49, 0.425], EDGE["certify"], 1.0)
    _line(ax, [0.152, 0.785], [0.425, 0.425], EDGE["certify"], 1.0)
    for x in (0.175, 0.48, 0.785):
        _arrow(ax, x, 0.425, x, 0.395, colour=EDGE["certify"])
    _line(ax, [0.635, 0.635], [0.49, 0.44], "#7F7F7F", 1.0)
    _line(ax, [0.255, 0.86], [0.44, 0.44], "#7F7F7F", 1.0)
    for x in (0.255, 0.86):
        _arrow(ax, x, 0.44, x, 0.395, colour="#7F7F7F")
    ax.text(0.495, 0.421, "audit labels", ha="left", va="top", fontsize=6.4, color=EDGE["certify"], style="italic")
    ax.text(0.64, 0.443, "scores", ha="left", va="bottom", fontsize=6.4, color="#5F5F5F", style="italic")
    # band 5: training
    _box(ax, 0.055, 0.04, 0.285, 0.16, "Training targets, by precedence: drone (class 0),\ncertified negative (class 2), ignore (class 1),\nbackground. Certified covered frames: background\nexcept around the remaining candidates. Other\npool frames and triage frames: ignored whole", "white", EDGE["train"], size=6.8)
    _box(ax, 0.39, 0.06, 0.23, 0.12, "Ignore-aware loss:\nno background loss inside\nignore regions; drones and\ncertified negatives keep theirs", "white", EDGE["train"])
    _box(ax, 0.67, 0.06, 0.25, 0.12, "Detector of round r + 1,\ntrained on the seed frames and\nevery round's human and\ncertified labels", "white", EDGE["train"])
    for x0 in (0.175, 0.48, 0.785):
        _line(ax, [x0, x0], [0.265, 0.225], EDGE["train"], 0.9)
    _line(ax, [0.175, 0.785], [0.225, 0.225], EDGE["train"], 0.9)
    _arrow(ax, 0.19, 0.225, 0.19, 0.2, colour=EDGE["train"])
    _arrow(ax, 0.34, 0.12, 0.39, 0.12); _arrow(ax, 0.62, 0.12, 0.67, 0.12)
    _line(ax, [0.92, 0.97, 0.97], [0.12, 0.12, 0.905], EDGE["site"], 1.4)
    _arrow(ax, 0.97, 0.905, 0.91, 0.905, colour=EDGE["site"], lw=1.4)
    ax.text(0.976, 0.5, "next round", rotation=90, ha="left", va="center", fontsize=7.2, color=EDGE["site"])
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_targets(path):
    """How one frame becomes training labels in each of the four cases of the precedence table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 2.9))
    titles = ["(a) Audit frame", "(b) Triage frame", "(c) Pool frame, certified covered (C2)", "(d) Pool frame, not certified"]
    blue, red = "#2E6DA4", "#A93226"
    for ax, title, case in zip(axes, titles, "abcd"):
        ax.set_xlim(0, 1); ax.set_ylim(0, 0.62); ax.set_aspect("equal"); ax.axis("off")
        hatched = case in "bd"
        ax.add_patch(Rectangle((0, 0), 1, 0.62, fc="#E6E6E6" if hatched else "white", ec="#4D4D4D", lw=1.0,
                               hatch="////" if hatched else None))
        ax.set_title(title, fontsize=8.2, color="#1F3864")
        def lab(x, y, t):
            ax.text(x, y, t, fontsize=6.3, ha="center", va="center", color="#1A1A1A",
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
        if case == "a":
            for x, y, w, h in ((0.15, 0.34, 0.08, 0.06), (0.6, 0.16, 0.05, 0.04), (0.78, 0.44, 0.06, 0.05)):
                ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=blue, lw=1.6))
            lab(0.5, 0.05, "every drone boxed by the operator")
        if case == "b":
            ax.add_patch(Rectangle((0.15, 0.34), 0.08, 0.06, fc="white", ec=blue, lw=1.6))
            ax.add_patch(Rectangle((0.55, 0.4), 0.07, 0.07, fc="white", ec=red, lw=1.6))
            lab(0.19, 0.27, "confirmed"); lab(0.585, 0.33, "rejected")
            lab(0.5, 0.06, "everything else ignored")
        if case in "cd":
            ax.add_patch(Rectangle((0.15, 0.34), 0.08, 0.06, fc="white", ec=blue, lw=1.6))
            ax.add_patch(Rectangle((0.55, 0.4), 0.07, 0.07, fc="white", ec=red, lw=1.6))
            lab(0.19, 0.27, "admitted (C1)"); lab(0.585, 0.33, "certified negative (C3)")
        if case == "c":
            ax.add_patch(Rectangle((0.76, 0.14), 0.09, 0.075, fc="#E6E6E6", ec="#7F7F7F", lw=0.8, hatch="////"))
            lab(0.805, 0.08, "remaining candidate")
            lab(0.33, 0.07, "background elsewhere")
        if case == "d":
            ax.add_patch(Rectangle((0.78, 0.16), 0.06, 0.05, fc="none", ec="#7F7F7F", lw=0.9, ls=(0, (2, 2))))
            lab(0.81, 0.09, "a missed drone may be here")
            lab(0.33, 0.07, "everything else ignored")
    handles = [Patch(fc="white", ec=blue, lw=1.6, label="Drone label (class 0)"),
               Patch(fc="white", ec=red, lw=1.6, label="Negative label (class 2)"),
               Patch(fc="#E6E6E6", ec="#7F7F7F", hatch="////", label="Ignored (class 1): no background loss"),
               Patch(fc="white", ec="#4D4D4D", label="Background: loss as usual")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.2, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=600)
    plt.close(fig)


NAMES = {"b1": "B1: human labels only", "b2": "B2: naive self-training", "duocert": "DuoCert",
         "no_c2c3": "DuoCert without C2 and C3", "local": "DuoCert, local masking", "b5": "B5: box-level conformal",
         "r1": "R1: oracle admission", "r2": "R2: all labels"}
COLOURS = {"b1": "#6B6B6B", "b2": "#D98C1F", "duocert": "#2E6DA4", "no_c2c3": "#8FB3D9", "local": "#1B7837",
           "b5": "#7A5195", "r1": "#3B3B3B", "r2": "#A0A0A0"}
MARKERS = {"b1": "s", "b2": "D", "duocert": "o", "no_c2c3": "v", "local": "^", "b5": "P", "r1": "X", "r2": "*"}


def _plain(ax, grid="y"):
    ax.grid(axis=grid, color="#E3E6EB", lw=0.5)
    ax.set_axisbelow(True)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(labelsize=7.5)


def _dots(ax, values: dict, methods: list, ref: float | None, xlabel: str, ref_label: str = "round-1 model"):
    """Horizontal dot plot: one row per method, a small dot per seed and a large marker at the mean."""
    for i, m in enumerate(methods):
        v = np.asarray(values.get(m, []), float)
        v = v[~np.isnan(v)]
        if not v.size:
            continue
        y = len(methods) - 1 - i
        jitter = np.linspace(-0.12, 0.12, v.size) if v.size > 1 else np.zeros(1)
        ax.scatter(v, y + jitter, s=9, color=COLOURS[m], alpha=0.55, lw=0, zorder=3)
        ax.scatter([v.mean()], [y], s=46, color=COLOURS[m], marker=MARKERS[m], edgecolor="white", lw=0.6, zorder=4)
        ax.text(v.mean(), y + 0.2, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=6.4, color="#333333")
    if ref is not None and not np.isnan(ref):
        ax.axvline(ref, color="#222222", lw=0.7, ls=(0, (4, 2)), zorder=2)
        ax.text(ref, -0.95, ref_label, ha="center", va="bottom", fontsize=6.4,
                bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([NAMES[m] for m in methods][::-1], fontsize=7.2)
    ax.set_ylim(-1.0, len(methods) - 0.35)
    ax.set_xlabel(xlabel, fontsize=8)
    _plain(ax, grid="x")


def _pad(ax, vals, ref=None, frac=0.18):
    vals = [v for v in vals if v == v]
    if ref is not None and ref == ref:
        vals = vals + [ref]
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 0.01)
    ax.set_xlim(lo - frac * span, hi + frac * span)


def fig_rounds(test, dev, labels, start_dev: float, start_test: float, path, methods=("b1", "b2", "duocert")):
    """Four rounds at S1. (a) Test AP50 after round 5, a dot per seed; (b) development AP50 after each round, mean and
    seed range; (c) the two label errors per round: share of the round's drones trained as background (solid) and share
    of drone labels that are wrong (dashed), B2 and DuoCert."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    methods = [m for m in methods if m in set(test.method)]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    vals = {m: test.loc[test.method == m, "ap50"].to_numpy() for m in methods}
    _dots(ax, vals, methods, start_test, "AP50 on the test images")
    _pad(ax, [x for v in vals.values() for x in v], start_test)
    ax.set_title("(a) Test images after round 5", fontsize=9, color="#1F3864")
    ax = axes[1]
    for j, m in enumerate(methods):
        g = dev[dev.method == m].groupby("round")["ap50"]
        r = np.r_[1, g.mean().index.to_numpy()] + (j - (len(methods) - 1) / 2) * 0.09
        mu = np.r_[start_dev, g.mean().to_numpy()]
        lo = np.r_[start_dev, g.min().to_numpy()]; hi = np.r_[start_dev, g.max().to_numpy()]
        ax.errorbar(r, mu, yerr=[np.clip(mu - lo, 0, None), np.clip(hi - mu, 0, None)], color=COLOURS[m], marker=MARKERS[m], ms=4.5, lw=1.3, capsize=2.2,
                    elinewidth=0.7, label=NAMES[m])
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Round", fontsize=8)
    ax.set_ylabel("AP50 on the development images", fontsize=8)
    ax.set_title("(b) Development images after each round", fontsize=9, color="#1F3864")
    ax.legend(fontsize=6.8, frameon=False, loc="upper left")
    _plain(ax)
    ax = axes[2]
    lab = labels[labels.method.isin(["b2", "duocert"])].groupby(["method", "round"])[["background_share", "share_wrong_positives"]].mean().reset_index()
    for m in ("b2", "duocert"):
        s = lab[lab.method == m]
        if s.empty:
            continue
        ax.plot(s["round"], s["background_share"], color=COLOURS[m], marker=MARKERS[m], ms=4.5, lw=1.4)
        ax.plot(s["round"], s["share_wrong_positives"], color=COLOURS[m], marker=MARKERS[m], ms=4.5, lw=1.1, ls=(0, (4, 2)), mfc="white")
    ax.set_xticks(sorted(lab["round"].unique())); ax.set_xlabel("Round", fontsize=8)
    ax.set_ylabel("Share", fontsize=8); ax.set_ylim(0, max(0.05, float(lab[["background_share", "share_wrong_positives"]].max().max()) * 1.6))
    handles = [Line2D([], [], color=COLOURS["b2"], marker=MARKERS["b2"], lw=1.4, label="B2"),
               Line2D([], [], color=COLOURS["duocert"], marker=MARKERS["duocert"], lw=1.4, label="DuoCert"),
               Line2D([], [], color="#444444", lw=1.4, label="drones trained as background"),
               Line2D([], [], color="#444444", lw=1.1, ls=(0, (4, 2)), label="drone labels that are wrong")]
    ax.legend(handles=handles, fontsize=6.6, frameon=False, loc="upper center", ncol=2, columnspacing=1.0)
    ax.set_title("(c) The two label errors, per round", fontsize=9, color="#1F3864")
    _plain(ax)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_one_round(test, sizes, quality, start_test: float, start_tiny: float, path,
                  methods=("b1", "b2", "b5", "no_c2c3", "local", "duocert", "r1", "r2")):
    """One round at S1. (a) Test AP50, a dot per seed; (b) test AP50 on tiny drones; (c) share of drone labels that are
    wrong against share of the round's drones trained as background, one marker per method (mean over seeds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [m for m in methods if m in set(test.method)]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), gridspec_kw={"width_ratios": [1.2, 1.0, 1.05]})
    ax = axes[0]
    vals = {m: test.loc[test.method == m, "ap50"].to_numpy() for m in methods}
    _dots(ax, vals, methods, start_test, "AP50 on the test images")
    _pad(ax, [x for v in vals.values() for x in v], start_test)
    ax.set_title("(a) Test images after one round", fontsize=9, color="#1F3864")
    ax = axes[1]
    tiny = sizes[sizes.size_group == "tiny"]
    tv = {m: tiny.loc[tiny.method == m, "ap"].to_numpy(float) for m in methods}
    _dots(ax, tv, methods, start_tiny, "AP50 on tiny test drones")
    _pad(ax, [x for v in tv.values() for x in v if x == x], start_tiny)
    ax.set_yticklabels([])
    ax.set_title("(b) Tiny drones (side under 16 pixels)", fontsize=9, color="#1F3864")
    ax = axes[2]
    q = quality.assign(bg=quality.drones_background / quality.drones.clip(lower=1)).groupby("method")[["bg", "share_wrong_positives"]].mean()
    for m in methods:
        if m not in q.index:
            continue
        ax.scatter(q.loc[m, "bg"], q.loc[m, "share_wrong_positives"], s=58 if m != "r2" else 90, color=COLOURS[m],
                   marker=MARKERS[m], edgecolor="white", lw=0.6, zorder=3, label=NAMES[m])
    ax.set_xlabel("Share of the round's drones trained as background", fontsize=8)
    ax.set_ylabel("Share of drone labels that are wrong", fontsize=8)
    ax.set_xlim(-0.03, max(0.3, float(q["bg"].max()) * 1.15)); ax.set_ylim(-0.01, max(0.05, float(q["share_wrong_positives"].max()) * 1.25))
    ax.legend(fontsize=6.4, frameon=False, loc="upper left", ncol=1, handletextpad=0.3, borderaxespad=0.2)
    ax.set_title("(c) The two label errors on the round's images", fontsize=9, color="#1F3864")
    _plain(ax, grid="both")
    fig.tight_layout(w_pad=1.8)
    fig.savefig(path, dpi=600)
    plt.close(fig)
