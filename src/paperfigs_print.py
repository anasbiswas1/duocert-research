"""Print-size versions of the paper's figures: drawn for a 17 cm text width with text of 6.5 points or more at the
printed size, at 600 dpi. Schematics are drawn directly; result figures are drawn from the committed reports."""
from __future__ import annotations

import numpy as np

BAND = {"site": "#EAF1F8", "detector": "#EEF6EC", "split": "#FBF3E4", "certify": "#F1EEF7", "train": "#F4F4F4"}
EDGE = {"site": "#2E6DA4", "detector": "#1B7837", "split": "#B9770E", "certify": "#5B4A8B", "train": "#4D4D4D"}
RED = "#A93226"
TEXT = "#1A1A1A"
TITLE = "#1F3864"
FS = 7.0          # body text at printed size
FS_SMALL = 6.5
WIDTH = 6.7       # inches, a 17 cm text width

NAMES = {"b1": "B1: human labels only", "b2": "B2: naive self-training", "duocert": "DuoCert",
         "no_c2c3": "DuoCert without C2 and C3", "local": "DuoCert, local masking", "b5": "B5: box-level conformal",
         "r1": "R1: oracle admission", "r2": "R2: all labels"}
COLOURS = {"b1": "#6B6B6B", "b2": "#D98C1F", "duocert": "#2E6DA4", "no_c2c3": "#8FB3D9", "local": "#1B7837",
           "b5": "#7A5195", "r1": "#3B3B3B", "r2": "#A0A0A0"}
MARKERS = {"b1": "s", "b2": "D", "duocert": "o", "no_c2c3": "v", "local": "^", "b5": "P", "r1": "X", "r2": "*"}


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS,
                         "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    return plt


def _plain(ax, grid="y"):
    ax.grid(axis=grid, color="#E3E6EB", lw=0.5)
    ax.set_axisbelow(True)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)


def _title(ax, text):
    ax.set_title(text, fontsize=FS + 0.5, color=TITLE, loc="left", pad=4)


# ---------------------------------------------------------------- schematics, drawn in inches

def _box(ax, x, y, w, h, text, edge, size=FS_SMALL, face="white", lw=0.9):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", fc=face, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=TEXT, linespacing=1.22)


def _arrow(ax, x0, y0, x1, y1, colour="#3A3A3A", lw=0.9):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=colour, lw=lw,
                                 shrinkA=0, shrinkB=0))


def _line(ax, xs, ys, colour, lw=0.9):
    ax.plot(xs, ys, color=colour, lw=lw, solid_capstyle="butt")


def fig_framework(path):
    """One DuoCert round at one site in five bands read as a path: footage, candidate builder (right to left), secret
    split and operator, certificates, training, and back to the detector."""
    plt = _setup()
    W, H = WIDTH, 6.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    L, R = 0.42, 6.30                     # box region
    def band(key, y0, y1, name):
        ax.add_patch(plt.Rectangle((0.04, y0), 6.36, y1 - y0, fc=BAND[key], ec="none"))
        ax.add_patch(plt.Rectangle((0.04, y0), 0.24, y1 - y0, fc=EDGE[key], ec="none"))
        ax.text(0.16, (y0 + y1) / 2, name, rotation=90, ha="center", va="center", fontsize=FS_SMALL, weight="bold", color="white")
    def row(n, gap):
        w = (R - L - gap * (n - 1)) / n
        return [L + i * (w + gap) for i in range(n)], w
    # band 1: footage
    band("site", 5.95, 6.70, "Footage")
    xs, w = row(3, 0.22); y, h = 6.07, 0.51
    _box(ax, xs[0], y, w, h, "Planted footage (threat model):\nmay join the round before the split", RED)
    _box(ax, xs[1], y, w, h, "New frames of round r\n(images, or video at\n5 frames per second)", EDGE["site"])
    _box(ax, xs[2], y, w, h, "Detector of round r, f$_r$\n(YOLO11n, image size 1280)", EDGE["site"])
    _arrow(ax, xs[0] + w, y + h / 2, xs[1], y + h / 2, RED); _arrow(ax, xs[1] + w, y + h / 2, xs[2], y + h / 2)
    det_x = xs[2] + w / 2; det_r = xs[2] + w
    # band 2: candidates, right to left
    band("detector", 4.70, 5.62, "M1  Candidates")
    xs2, w2 = row(4, 0.14); y2, h2 = 4.80, 0.62
    _box(ax, xs2[3], y2, w2, h2, "Candidates: the detector's\nboxes with confidence\n0.05 or more", EDGE["detector"])
    _box(ax, xs2[2], y2, w2, h2, "Features: confidence,\nstability under flip and\ntwo image sizes,\nEigen-CAM share", EDGE["detector"])
    _box(ax, xs2[1], y2, w2, h2, "Q = 3 slots per frame:\nthe top candidates,\nstored in random order", EDGE["detector"])
    _box(ax, xs2[0], y2, w2, h2, "Coverage score u(x):\nstrongest weak response\n(0.001 to 0.05) away\nfrom the candidates", EDGE["detector"])
    _arrow(ax, xs2[3] + w2 / 2, y, xs2[3] + w2 / 2, y2 + h2)
    for i in (3, 2):
        _arrow(ax, xs2[i], y2 + h2 / 2, xs2[i - 1] + w2, y2 + h2 / 2)
    bus = 5.52
    _line(ax, [det_x - 0.25, det_x - 0.25], [y, bus], EDGE["detector"]); _line(ax, [det_x - 0.25, xs2[0] + w2 / 2], [bus, bus], EDGE["detector"])
    _arrow(ax, xs2[0] + w2 / 2, bus, xs2[0] + w2 / 2, y2 + h2, EDGE["detector"])
    ax.text((xs2[0] + det_x) / 2 - 0.4, bus + 0.025, "same detector run", ha="center", va="bottom", fontsize=FS_SMALL - 0.3,
            style="italic", color=EDGE["detector"])
    # band 3: split and operator
    band("split", 3.30, 4.37, "M3  Split")
    xs3, w3 = row(4, 0.14); y3, h3 = 3.38, 0.78
    _box(ax, xs3[0], y3, w3, h3, "Audit A, 100 random\nframes: the operator\nboxes every drone\n(1 frame-equivalent each)", EDGE["split"])
    _box(ax, xs3[1], y3, w3, h3, "Triage zone T, 10 in 100\nframes: the 200 most\nuncertain candidates,\nconfirmed, redrawn\nor rejected", EDGE["split"])
    _box(ax, xs3[2], y3, w3, h3, "Scorers q$_{cor}$ and q$_{tch}$,\nfitted on the triage\ndecisions only", EDGE["split"])
    _box(ax, xs3[3], y3, w3, h3, "Pool P, the rest:\nno human label;\nwhat is certified", EDGE["split"])
    bus3 = 4.25
    sx = xs2[1] + w2 / 2
    _line(ax, [sx, sx], [y2, bus3], EDGE["split"])
    _line(ax, [xs3[0] + w3 / 2, xs3[3] + w3 / 2], [bus3, bus3], EDGE["split"])
    for i in (0, 1, 3):
        _arrow(ax, xs3[i] + w3 / 2, bus3, xs3[i] + w3 / 2, y3 + h3, EDGE["split"])
    ax.text((xs3[1] + xs3[3] + w3) / 2 + 0.35, bus3 + 0.025, "uniform split with a fresh secret seed, drawn after the footage is fixed",
            ha="center", va="bottom", fontsize=FS_SMALL - 0.3, style="italic", color=EDGE["split"])
    _arrow(ax, xs3[1] + w3, y3 + h3 / 2, xs3[2], y3 + h3 / 2)
    # band 4: certificates
    band("certify", 1.85, 2.97, "Certificates")
    xs4, w4 = row(3, 0.22); y4, h4 = 1.93, 0.76
    _box(ax, xs4[0], y4, w4, h4, "C1  Positive labels\nconformal e-values, one random\nslot per audited frame, e-BH at\nlevel $\\alpha$: share of wrong boxes $\\leq \\alpha$", EDGE["certify"])
    _box(ax, xs4[1], y4, w4, h4, "C2  Frame coverage\nconformal p-values on u(x),\nBenjamini and Hochberg step at\nlevel $\\beta$: share that hides a\nmissed drone $\\leq \\beta$", EDGE["certify"])
    _box(ax, xs4[2], y4, w4, h4, "C3  Certified negatives\nas C1 with the touch score,\ne-BH at level $\\gamma$: share that\ntouches a drone $\\leq \\gamma$", EDGE["certify"])
    ab, sb = 2.86, 2.91                    # audit bus and scorer bus
    ax0 = xs3[0] + w3 / 2
    _line(ax, [ax0, ax0], [y3, ab], EDGE["certify"])
    _line(ax, [min(ax0, xs4[0] + w4 * 0.35), xs4[2] + w4 * 0.35], [ab, ab], EDGE["certify"])
    for x in (xs4[0] + w4 * 0.35, xs4[1] + w4 / 2, xs4[2] + w4 * 0.35):
        _arrow(ax, x, ab, x, y4 + h4, EDGE["certify"])
    scx = xs3[2] + w3 / 2
    _line(ax, [scx, scx], [y3, sb], "#7F7F7F")
    _line(ax, [xs4[0] + w4 * 0.7, xs4[2] + w4 * 0.7], [sb, sb], "#7F7F7F")
    for x in (xs4[0] + w4 * 0.7, xs4[2] + w4 * 0.7):
        _arrow(ax, x, sb, x, y4 + h4, "#7F7F7F")
    ax.text(xs4[1] + w4 * 0.56, ab - 0.025, "audit labels", ha="left", va="top", fontsize=FS_SMALL - 0.3, color=EDGE["certify"], style="italic")
    ax.text(scx + 0.05, sb + 0.02, "scores", ha="left", va="bottom", fontsize=FS_SMALL - 0.3, color="#5F5F5F", style="italic")
    # band 5: training
    band("train", 0.05, 1.52, "Training")
    xs5, w5 = row(3, 0.22); y5, h5 = 0.15, 1.12
    _box(ax, xs5[0], y5, w5, h5, "Training targets, by precedence:\ndrone (class 0), certified negative\n(class 2), ignore (class 1),\nbackground. Certified covered\nframes: background except around\nthe remaining candidates. Other\npool and triage frames: ignored", EDGE["train"])
    _box(ax, xs5[1], y5 + 0.16, w5, h5 - 0.32, "Ignore-aware loss:\nno background loss inside\nignore regions; drones and\ncertified negatives keep theirs", EDGE["train"])
    _box(ax, xs5[2], y5 + 0.16, w5, h5 - 0.32, "Detector of round r + 1,\ntrained on the seed frames\nand every round's human\nand certified labels", EDGE["train"])
    tb = 1.42
    for x in (xs4[0] + w4 / 2, xs4[1] + w4 / 2, xs4[2] + w4 / 2):
        _line(ax, [x, x], [y4, tb], EDGE["train"])
    _line(ax, [xs4[0] + w4 / 2, xs4[2] + w4 / 2], [tb, tb], EDGE["train"])
    _arrow(ax, xs5[0] + w5 / 2, tb, xs5[0] + w5 / 2, y5 + h5, EDGE["train"])
    _arrow(ax, xs5[0] + w5, y5 + h5 / 2, xs5[1], y5 + h5 / 2); _arrow(ax, xs5[1] + w5, y5 + h5 / 2, xs5[2], y5 + h5 / 2)
    rx = 6.47
    _line(ax, [xs5[2] + w5, rx, rx], [y5 + h5 / 2, y5 + h5 / 2, y + h / 2], EDGE["site"], 1.2)
    _arrow(ax, rx, y + h / 2, det_r, y + h / 2, EDGE["site"], 1.2)
    ax.text(rx + 0.03, 3.3, "next round", rotation=90, ha="left", va="center", fontsize=FS_SMALL, color=EDGE["site"])
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_targets(path):
    """How a frame becomes training labels, four cases in a 2 x 2 grid."""
    plt = _setup()
    from matplotlib.patches import Patch, Rectangle
    blue, red = "#2E6DA4", RED
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.3))
    titles = {"a": "(a) Audit frame", "b": "(b) Triage frame", "c": "(c) Pool frame, certified covered (C2)",
              "d": "(d) Pool frame, not certified"}
    for ax, case in zip(axes.ravel(), "abcd"):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
        ignored_whole = case in "bd"
        ax.add_patch(Rectangle((0, 0), 1, 1, fc="#E6E6E6" if ignored_whole else "white", ec="#7F7F7F", lw=0.8,
                               hatch="////" if ignored_whole else None))
        ax.set_title(titles[case], fontsize=FS, color=TITLE, loc="left", pad=3)
        def lab(x, yy, t):
            ax.text(x, yy, t, ha="center", va="center", fontsize=FS_SMALL, color=TEXT, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.95))
        if case == "a":
            for x, yy, w, h in ((0.15, 0.5, 0.09, 0.08), (0.6, 0.25, 0.06, 0.06), (0.8, 0.62, 0.07, 0.07)):
                ax.add_patch(Rectangle((x, yy), w, h, fc="none", ec=blue, lw=1.4))
            lab(0.5, 0.08, "every drone boxed by the operator; the rest is background")
        if case == "b":
            ax.add_patch(Rectangle((0.18, 0.5), 0.09, 0.08, fc="white", ec=blue, lw=1.4))
            ax.add_patch(Rectangle((0.62, 0.55), 0.08, 0.08, fc="white", ec=red, lw=1.4))
            lab(0.225, 0.4, "confirmed"); lab(0.66, 0.45, "rejected")
            lab(0.5, 0.08, "everything else ignored")
        if case in "cd":
            ax.add_patch(Rectangle((0.15, 0.5), 0.09, 0.08, fc="white", ec=blue, lw=1.4))
            ax.add_patch(Rectangle((0.55, 0.58), 0.08, 0.08, fc="white", ec=red, lw=1.4))
            lab(0.195, 0.4, "admitted (C1)"); lab(0.59, 0.48, "certified negative (C3)")
        if case == "c":
            ax.add_patch(Rectangle((0.76, 0.2), 0.1, 0.09, fc="#E6E6E6", ec="#7F7F7F", lw=0.8, hatch="////"))
            lab(0.81, 0.12, "remaining candidate")
            lab(0.33, 0.12, "background elsewhere")
        if case == "d":
            ax.add_patch(Rectangle((0.78, 0.22), 0.07, 0.06, fc="none", ec="#7F7F7F", lw=0.9, ls=(0, (2, 2))))
            lab(0.81, 0.11, "a missed drone\nmay be here")
            lab(0.3, 0.13, "everything else ignored")
    handles = [Patch(fc="white", ec=blue, lw=1.4, label="Drone label (class 0)"),
               Patch(fc="white", ec=red, lw=1.4, label="Negative label (class 2)"),
               Patch(fc="#E6E6E6", ec="#7F7F7F", hatch="////", label="Ignored (class 1): no background loss"),
               Patch(fc="white", ec="#4D4D4D", label="Background: loss as usual")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=FS_SMALL, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=1.0, w_pad=1.2)
    fig.savefig(path, dpi=600)
    plt.close(fig)


# ---------------------------------------------------------------- result figures, drawn from the reports

def _errbar(ax, x, mean, upper, colour, marker, label=None, ms=4.0):
    ax.errorbar([x], [mean], yerr=[[0], [max(upper - mean, 0)]], fmt=marker, color=colour, ms=ms, capsize=2, lw=0.7,
                label=label)


def fig_validity(validity, broken, path):
    """(a) Mean realised error over redrawn secret splits, working and broken copies; (b) admitted share and power of
    the working copy."""
    plt = _setup()
    W = {"s1_s1only": "S1\nS1-only", "s1_global": "S1\nglobal", "s4_global": "S4\nglobal", "s5_global": "S5\nglobal"}
    rows = [(w, c) for w in W for c in ("c1", "c2", "c3") if ((validity.world == w) & (validity.certificate == c)).any()]
    labels = [f"{c.upper()}\n{W[w]}" for w, c in rows]
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.9), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
    ax = axes[0]
    style = {"working": ("Working copy", "#2E6DA4", "o"), "triage_calibration": ("Broken: calibrated on triage", "#D98C1F", "s"),
             "confident_audit": ("Broken: audit of the surest frames", "#6B6B6B", "^")}
    for k, (w, c) in enumerate(rows):
        for j, (var, (name, colour, marker)) in enumerate(style.items()):
            t = validity if var == "working" else broken[broken.variant == var]
            sub = t[(t.world == w) & (t.certificate == c)]
            if len(sub):
                _errbar(ax, k + (j - 1) * 0.22, float(sub["mean"].iloc[0]), float(sub["upper"].iloc[0]), colour, marker,
                        name if k == 0 else None)
    ax.axhline(0.1, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.45, 0.106, "level 0.1", ha="left", va="bottom", fontsize=FS_SMALL)
    ax.set_ylabel("Mean realised error"); ax.set_ylim(0, 0.74)
    ax.legend(loc="upper left", frameon=False, ncol=3, handletextpad=0.3, columnspacing=1.0)
    _title(ax, "(a) Realised error over redrawn secret splits")
    _plain(ax)
    ax = axes[1]
    sh = [float(validity[(validity.world == w) & (validity.certificate == c)]["mean_share"].iloc[0]) for w, c in rows]
    pw = [float(validity[(validity.world == w) & (validity.certificate == c)]["mean_power"].iloc[0]) for w, c in rows]
    x = np.arange(len(rows))
    ax.bar(x - 0.19, sh, width=0.36, color="#2E6DA4", label="Admitted share of slots (C1, C3) or frames (C2)")
    ax.bar(x + 0.19, pw, width=0.36, color="#9DC3E6", label="Power")
    for xx, v in zip(x - 0.19, sh):
        ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8)
    for xx, v in zip(x + 0.19, pw):
        ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Share")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    _title(ax, "(b) What the working copy admits")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=FS_SMALL)
    _plain(ax)
    fig.tight_layout(h_pad=0.8)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_stress(validity, fates, path):
    """(a) Mean realised error of the three certificates under each condition; (b) share of drones the training
    labels call background, B2 and DuoCert."""
    plt = _setup()
    names = {"clean": "Clean round", "planted": "Bird-like drones\nplanted", "fog": "Fog", "low_light": "Low light"}
    conds = [c for c in names if c in set(validity.condition)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    style = {"c1": ("C1", "#2E6DA4", "o"), "c2": ("C2", "#1B7837", "s"), "c3": ("C3", "#6B6B6B", "^")}
    for j, (c, (name, colour, marker)) in enumerate(style.items()):
        sub = validity[validity.certificate == c].set_index("condition").reindex(conds)
        for k, cond in enumerate(conds):
            _errbar(ax, k + (j - 1) * 0.2, float(sub.loc[cond, "mean"]), float(sub.loc[cond, "upper"]), colour, marker,
                    name if k == 0 else None)
    ax.axhline(0.1, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(len(conds) - 0.5, 0.102, "level 0.1", ha="right", va="bottom", fontsize=FS_SMALL)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([names[c] for c in conds])
    ax.set_ylabel("Mean realised error"); ax.set_ylim(0, 0.13)
    ax.legend(loc="lower left", frameon=False, ncol=3, handletextpad=0.2, columnspacing=0.8)
    _title(ax, "(a) Certificates under attack and scene change")
    _plain(ax)
    ax = axes[1]
    groups = [(c, "all") for c in conds] + ([("planted", "planted")] if "planted" in conds else [])
    glab = {"clean": "Clean", "planted": "Planted", "fog": "Fog", "low_light": "Low\nlight"}
    labels = [glab[c] + ("\n(planted\ndrones)" if g == "planted" else "") for c, g in groups]
    for j, (m, colour, name) in enumerate((("b2", "#D98C1F", "B2: naive self-training"), ("duocert", "#2E6DA4", "DuoCert"))):
        vals = []
        for c, g in groups:
            sub = fates[(fates.condition == c) & (fates.method == m) & (fates.drones_kind == g)]
            vals.append(float((sub.background / sub.drones.clip(lower=1)).mean()) if len(sub) else np.nan)
        x = np.arange(len(groups)) + (j - 0.5) * 0.38
        ax.bar(x, vals, width=0.36, color=colour, label=name)
        for xx, v in zip(x, vals):
            ax.text(xx, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(labels)
    ax.set_ylabel("Drones trained as background"); ax.set_ylim(0, 1.0)
    ax.legend(loc="upper left", frameon=False)
    _title(ax, "(b) Drones the labels call background")
    _plain(ax)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_ablations(table, path, world="s1_s1only"):
    """One change at a time, S1-only model: (a) mean realised error of each certificate with its one-sided bound and
    the level; (b) share of correct boxes C1 admits."""
    plt = _setup()
    nm = {"baseline": "As designed", "raw_confidence": "Raw confidence as score", "box_level_bh": "Box-level selection (C1)",
          "operator_mistakes": "Operator mistakes", "Q_2": "Q = 2", "Q_5": "Q = 5", "audit_50": "Audit of 50 frames",
          "audit_200": "Audit of 200 frames", "level_0.05": "Levels 0.05", "level_0.2": "Levels 0.2", "iou_0.5": "Correct box at IoU 0.5"}
    t = table[table.world == world]
    rows = [k for k in nm if (t.ablation == k).any()]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), sharey=True, gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    style = {"c1": ("C1", "#2E6DA4", "o"), "c2": ("C2", "#1B7837", "s"), "c3": ("C3", "#6B6B6B", "^")}
    for i, k in enumerate(rows):
        y = len(rows) - 1 - i
        sub = t[t.ablation == k].set_index("certificate")
        lvl = float(sub["level"].iloc[0])
        ax.plot([lvl, lvl], [y - 0.38, y + 0.38], color="#222222", lw=0.8, ls=(0, (3, 2)))
        for j, (c, (name, colour, marker)) in enumerate(style.items()):
            if c in sub.index:
                m, u = float(sub.loc[c, "mean"]), float(sub.loc[c, "upper"])
                ax.errorbar([m], [y + (1 - j) * 0.22], xerr=[[0], [max(u - m, 0)]], fmt=marker, color=colour, ms=3.6,
                            capsize=1.8, lw=0.7, label=name if i == 0 else None)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([nm[k] for k in rows][::-1])
    ax.set_xlabel("Mean realised error (dashes: the level)"); ax.set_xlim(-0.006, 0.23)
    ax.legend(loc="lower right", frameon=False, ncol=3, handletextpad=0.2, columnspacing=0.8)
    _title(ax, "(a) Realised error under each change")
    _plain(ax, grid="x")
    ax = axes[1]
    pw = [float(t[(t.ablation == k) & (t.certificate == "c1")]["mean_power"].iloc[0]) for k in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, pw, height=0.6, color="#2E6DA4")
    for yy, v in zip(y, pw):
        ax.text(v + 0.015, yy, f"{v:.2f}", va="center", fontsize=5.8)
    ax.set_xlim(0, 1.05); ax.set_xlabel("Share of correct boxes C1 admits")
    _title(ax, "(b) Power of C1")
    _plain(ax, grid="x")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def _dots(ax, values, methods, ref, xlabel, ref_label="round-1 model", show_labels=True):
    for i, m in enumerate(methods):
        v = np.asarray(values.get(m, []), float)
        v = v[~np.isnan(v)]
        if not v.size:
            continue
        y = len(methods) - 1 - i
        jit = np.linspace(-0.13, 0.13, v.size) if v.size > 1 else np.zeros(1)
        ax.scatter(v, y + jit, s=6, color=COLOURS[m], alpha=0.6, lw=0, zorder=3)
        ax.scatter([v.mean()], [y], s=26, color=COLOURS[m], marker=MARKERS[m], edgecolor="white", lw=0.5, zorder=4)
        ax.text(v.mean(), y + 0.2, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=5.8, color="#333333")
    if ref is not None and ref == ref:
        ax.axvline(ref, color="#222222", lw=0.6, ls=(0, (4, 2)), zorder=2)
        ax.text(ref, -0.95, ref_label, ha="center", va="bottom", fontsize=5.8, bbox=dict(fc="white", ec="none", pad=0.3))
    ax.set_yticks(range(len(methods)))
    if show_labels:
        ax.set_yticklabels([NAMES[m] for m in methods][::-1])
    else:
        ax.tick_params(labelleft=False)
    ax.set_ylim(-1.0, len(methods) - 0.3)
    ax.set_xlabel(xlabel)
    _plain(ax, grid="x")


def _pad(ax, vals, ref=None, frac=0.15):
    vals = [v for v in vals if v == v] + ([ref] if ref is not None and ref == ref else [])
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 0.01)
    ax.set_xlim(lo - frac * span, hi + frac * span)


def fig_rounds(test, dev, labels, start_dev, start_test, path, methods=("b1", "b2", "duocert")):
    """Four rounds at S1: (a) test AP50 after round 5, a dot per seed; (b) development AP50 after each round, mean and
    seed range; (c) the two label errors per round, B2 and DuoCert."""
    plt = _setup()
    from matplotlib.lines import Line2D
    methods = [m for m in methods if m in set(test.method)]
    fig = plt.figure(figsize=(WIDTH, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.75, 1], hspace=0.78, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    vals = {m: test.loc[test.method == m, "ap50"].to_numpy() for m in methods}
    _dots(ax, vals, methods, start_test, "AP50 on the test images")
    _pad(ax, [x for v in vals.values() for x in v], start_test)
    _title(ax, "(a) Test images after round 5")
    ax = fig.add_subplot(gs[1, 0])
    for j, m in enumerate(methods):
        g = dev[dev.method == m].groupby("round")["ap50"]
        r = np.r_[1, g.mean().index.to_numpy()] + (j - (len(methods) - 1) / 2) * 0.1
        mu = np.r_[start_dev, g.mean().to_numpy()]
        lo = np.r_[start_dev, g.min().to_numpy()]; hi = np.r_[start_dev, g.max().to_numpy()]
        ax.errorbar(r, mu, yerr=[np.clip(mu - lo, 0, None), np.clip(hi - mu, 0, None)], color=COLOURS[m], marker=MARKERS[m],
                    ms=3.4, lw=1.0, capsize=1.6, elinewidth=0.6, label=NAMES[m])
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Round"); ax.set_ylabel("Development AP50")
    hs, ls = ax.get_legend_handles_labels()
    fig.legend(hs, ls, loc="center", bbox_to_anchor=(0.5, 0.515), ncol=3, frameon=False, handlelength=1.8, columnspacing=1.6)
    _title(ax, "(b) Development images")
    _plain(ax)
    ax = fig.add_subplot(gs[1, 1])
    lab = labels[labels.method.isin(["b2", "duocert"])].groupby(["method", "round"])[["background_share", "share_wrong_positives"]].mean().reset_index()
    for m in ("b2", "duocert"):
        s = lab[lab.method == m]
        ax.plot(s["round"], s["background_share"], color=COLOURS[m], marker=MARKERS[m], ms=3.4, lw=1.1)
        ax.plot(s["round"], s["share_wrong_positives"], color=COLOURS[m], marker=MARKERS[m], ms=3.4, lw=0.9, ls=(0, (4, 2)), mfc="white")
    ax.set_xticks(sorted(lab["round"].unique())); ax.set_xlabel("Round"); ax.set_ylabel("Share of drones or labels")
    ax.set_ylim(0, max(0.05, float(lab[["background_share", "share_wrong_positives"]].max().max()) * 1.7))
    handles = [Line2D([], [], color=COLOURS["b2"], marker=MARKERS["b2"], ms=3.4, lw=1.1, label="B2"),
               Line2D([], [], color=COLOURS["duocert"], marker=MARKERS["duocert"], ms=3.4, lw=1.1, label="DuoCert"),
               Line2D([], [], color="#444444", lw=1.1, label="drones as background"),
               Line2D([], [], color="#444444", lw=0.9, ls=(0, (4, 2)), label="wrong drone labels")]
    ax.legend(handles=handles, loc="upper center", frameon=False, ncol=2, columnspacing=0.8, handlelength=1.6)
    _title(ax, "(c) The two label errors")
    _plain(ax)
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_one_round(test, sizes, quality, start_test, start_tiny, path,
                  methods=("b1", "b2", "b5", "no_c2c3", "local", "duocert", "r1", "r2")):
    """One round at S1: (a) test AP50; (b) test AP50 on tiny drones; (c) the two label errors per method."""
    plt = _setup()
    methods = [m for m in methods if m in set(test.method)]
    fig = plt.figure(figsize=(WIDTH, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.42, wspace=0.14, width_ratios=[1, 0.72])
    ax = fig.add_subplot(gs[0, 0])
    vals = {m: test.loc[test.method == m, "ap50"].to_numpy() for m in methods}
    _dots(ax, vals, methods, start_test, "AP50 on the test images")
    _pad(ax, [x for v in vals.values() for x in v], start_test)
    _title(ax, "(a) Test images after one round")
    ax2 = fig.add_subplot(gs[0, 1])
    tiny = sizes[sizes.size_group == "tiny"]
    tv = {m: tiny.loc[tiny.method == m, "ap"].to_numpy(float) for m in methods}
    _dots(ax2, tv, methods, start_tiny, "AP50 on tiny test drones", show_labels=False)
    _pad(ax2, [x for v in tv.values() for x in v if x == x], start_tiny)
    _title(ax2, "(b) Tiny drones")
    ax3 = fig.add_subplot(gs[1, :])
    q = quality.assign(bg=quality.drones_background / quality.drones.clip(lower=1)).groupby("method")[["bg", "share_wrong_positives"]].mean()
    for m in methods:
        if m in q.index:
            ax3.scatter(q.loc[m, "bg"], q.loc[m, "share_wrong_positives"], s=34 if m != "r2" else 60, color=COLOURS[m],
                        marker=MARKERS[m], edgecolor="white", lw=0.5, zorder=3, label=NAMES[m])
    ax3.set_xlabel("Share of the round's drones trained as background"); ax3.set_ylabel("Share of drone labels\nthat are wrong")
    ax3.set_xlim(-0.02, max(0.3, float(q["bg"].max()) * 1.12)); ax3.set_ylim(-0.008, max(0.05, float(q["share_wrong_positives"].max()) * 1.65))
    ax3.legend(loc="upper right", frameon=False, handletextpad=0.3, ncol=2, columnspacing=1.0)
    _title(ax3, "(c) The two label errors on the round's images (B1 and R2 sit at the origin)")
    _plain(ax3, grid="both")
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


ATTACK_METHODS = ("b1", "b2", "no_c2c3", "duocert")
FATE_PARTS = (("labelled", "Labelled as drone", "#2E6DA4", "white"), ("ignored", "Inside an ignore region", "#9DC3E6", TEXT),
              ("background", "Trained as background", RED, "white"), ("unused", "Frame not used", "#D0D0D0", TEXT))


def _pairs(ax, clean, planted, methods, ref, xlabel, show_labels=True, fmt="{:.3f}"):
    """One row per method: the mean of the detectors retrained on the clean round (open marker) and on the planted round
    (filled marker), joined by a line, with a small dot per seed."""
    for i, m in enumerate(methods):
        y = len(methods) - 1 - i
        c = np.asarray(clean.get(m, []), float); c = c[~np.isnan(c)]
        a = np.asarray(planted.get(m, []), float); a = a[~np.isnan(a)]
        if c.size and a.size:
            ax.plot([c.mean(), a.mean()], [y, y], color=COLOURS[m], lw=1.1, zorder=2)
        for v, filled, va, dy in ((c, False, "top", -0.2), (a, True, "bottom", 0.2)):
            if not v.size:
                continue
            ax.scatter(v, np.full(v.size, y), s=5, color=COLOURS[m], alpha=0.55, lw=0, zorder=3)
            ax.scatter([v.mean()], [y], s=30, marker=MARKERS[m], zorder=4, lw=0.9,
                       facecolor=COLOURS[m] if filled else "white", edgecolor=COLOURS[m])
            ax.text(v.mean(), y + dy, fmt.format(v.mean()), ha="center", va=va, fontsize=FS_SMALL, color="#333333", zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.25, alpha=0.9))
    if ref is not None and ref == ref:
        ax.axvline(ref, color="#222222", lw=0.6, ls=(0, (4, 2)), zorder=1)
    ax.set_yticks(range(len(methods)))
    if show_labels:
        ax.set_yticklabels([NAMES[m] for m in methods][::-1])
    else:
        ax.tick_params(labelleft=False)
    ax.set_ylim(-0.75, len(methods) - 0.3)
    ax.set_xlabel(xlabel)
    _plain(ax, grid="x")


def fig_attack(planted_eval, test_eval, targets, path, methods=ATTACK_METHODS):
    """Retraining on planted footage at S1, one round: (a) AP50 on the planted drones of the test images; (b) share of
    those drones found at confidence 0.25 or more; (c) AP50 on the unchanged test images; (d) what each method's
    training labels do with the planted drones of the round. Open markers: retrained on the clean round; filled markers:
    retrained on the planted round; dashed line: the round-1 model."""
    plt = _setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    methods = [m for m in methods if m in set(targets.method)]
    fig = plt.figure(figsize=(WIDTH, 5.2))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.12, width_ratios=[1, 1])
    pe = planted_eval[planted_eval.seed >= 0]
    r1 = planted_eval[planted_eval.method == "round1"]
    te = test_eval[test_eval.seed >= 0]
    r1t = test_eval[test_eval.method == "round1"]

    def split(table, col):
        return ({m: table.loc[(table.method == m) & (table.training == "clean round"), col].to_numpy(float) for m in methods},
                {m: table.loc[(table.method == m) & (table.training == "planted round"), col].to_numpy(float) for m in methods})

    panels = ((gs[0, 0], pe, "ap50_planted", r1, "AP50 on the planted test drones", "(a) Planted drones in the test images", True),
              (gs[0, 1], pe, "found_planted_0.25", r1, "Share found at confidence 0.25 or more", "(b) Planted drones found", False),
              (gs[1, 0], te, "ap50", r1t, "AP50 on the unchanged test images", "(c) Unchanged test images", True))
    for spec, table, col, ref_t, xlabel, title, show in panels:
        ax = fig.add_subplot(spec)
        c, a = split(table, col)
        ref = float(ref_t[col].iloc[0]) if len(ref_t) else None
        _pairs(ax, c, a, methods, ref, xlabel, show_labels=show, fmt="{:.2f}" if col.startswith("found") else "{:.3f}")
        vals = [x for d in (c, a) for v in d.values() for x in v if x == x] + ([ref] if ref is not None else [])
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 0.02)
        ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
        _title(ax, title)
    ax = fig.add_subplot(gs[1, 1])
    q = targets.groupby("method")[[f"planted_{k}" for k, *_ in FATE_PARTS] + ["planted_drones"]].mean().reindex(methods)
    left = np.zeros(len(methods))
    ys = np.arange(len(methods))[::-1]
    for key, label, colour, tcol in FATE_PARTS:
        v = (q[f"planted_{key}"] / q["planted_drones"].clip(lower=1)).to_numpy(float)
        ax.barh(ys, v, left=left, height=0.58, color=colour, label=label)
        for y, l0, w in zip(ys, left, v):
            if w >= 0.1:
                ax.text(l0 + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=FS_SMALL, color=tcol)
        left += v
    ax.set_yticks(ys); ax.tick_params(labelleft=False)
    ax.set_ylim(-0.75, len(methods) - 0.3)
    ax.set_xlim(0, 1); ax.set_xlabel("Share of the round's planted drones")
    _title(ax, "(d) Planted drones in the training labels")
    _plain(ax, grid="x")
    handles = [Line2D([], [], marker="o", ls="none", mfc="white", mec="#444444", ms=4.5, label="Retrained on the clean round"),
               Line2D([], [], marker="o", ls="none", mfc="#444444", mec="#444444", ms=4.5, label="Retrained on the planted round"),
               Line2D([], [], color="#222222", lw=0.6, ls=(0, (4, 2)), label="Round-1 model")]
    handles += [Patch(color=colour, label=label) for _, label, colour, _ in FATE_PARTS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=4, frameon=False, handlelength=1.4,
               columnspacing=1.1, handletextpad=0.4)
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_transfer(table, path, methods=("b1", "b2", "duocert")):
    """Site X, never seen in training, scored with the round-5 detectors of each method (a dot per seed, a large marker at
    the mean; dashed line: the round-1 model), a target hit when a box's centre lies inside its label: (a) drone AP on
    visible frames; (b) on thermal frames; (c) the share of labelled birds called drones at confidence 0.25 or more;
    (d) boxes at confidence 0.5 or more per 1,000 frames of the bird, airplane and helicopter videos."""
    plt = _setup()
    t = table[table.seed >= 0]
    r1 = table[table.method == "round1"]
    methods = [m for m in methods if m in set(t.method)]
    fig = plt.figure(figsize=(WIDTH, 4.0))
    gs = fig.add_gridspec(2, 2, hspace=0.75, wspace=0.12)
    panels = (("ap_drone_visible", "Drone AP, visible frames", "(a) Drones, visible light", "{:.3f}"),
              ("ap_drone_thermal", "Drone AP, thermal frames", "(b) Drones, thermal light", "{:.3f}"),
              ("birds_called_drone_0.25", "Share of birds called drones", "(c) Birds called drones", "{:.2f}"),
              ("boxes_non_drone_videos_0.5_per_1000", "Boxes per 1,000 frames", "(d) Boxes in videos with no drone", "{:.0f}"))
    for i, (col, xlabel, title, fmt) in enumerate(panels):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        vals = {m: t.loc[t.method == m, col].to_numpy(float) for m in methods}
        ref = float(r1[col].iloc[0]) if len(r1) else None
        for j, m in enumerate(methods):
            v = vals[m][~np.isnan(vals[m])]
            if not v.size:
                continue
            y = len(methods) - 1 - j
            ax.scatter(v, np.full(v.size, y), s=6, color=COLOURS[m], alpha=0.6, lw=0, zorder=3)
            ax.scatter([v.mean()], [y], s=28, color=COLOURS[m], marker=MARKERS[m], edgecolor="white", lw=0.5, zorder=4)
            ax.text(v.mean(), y + 0.22, fmt.format(v.mean()), ha="center", va="bottom", fontsize=FS_SMALL, color="#333333",
                    zorder=5, bbox=dict(fc="white", ec="none", pad=0.25, alpha=0.9))
        if ref is not None and ref == ref:
            ax.axvline(ref, color="#222222", lw=0.6, ls=(0, (4, 2)), zorder=2)
        ax.set_yticks(range(len(methods)))
        if i % 2 == 0:
            ax.set_yticklabels([NAMES[m] for m in methods][::-1])
        else:
            ax.tick_params(labelleft=False)
        ax.set_ylim(-0.6, len(methods) - 0.25)
        ax.set_xlabel(xlabel)
        allv = [x for v in vals.values() for x in v if x == x] + ([ref] if ref is not None and ref == ref else [])
        lo, hi = min(allv), max(allv)
        span = max(hi - lo, 0.02 if hi <= 1 else 2.0)
        ax.set_xlim(lo - 0.15 * span, hi + 0.15 * span)
        _plain(ax, grid="x")
        _title(ax, title)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="#222222", lw=0.6, ls=(0, (4, 2)), label="Round-1 model")], loc="lower center",
               bbox_to_anchor=(0.55, -0.04), frameon=False)
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
