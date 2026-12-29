"""One labelling round turned into training targets: DuoCert (plan v2, Sections 6.2 to 6.8) with its two Stage 1
ablations, the budget-matched baselines B1 and B2 (Section 7.5), the box-level conformal competitor B5 and the
references R1 and R2; and the quality of every method's labels measured against the hidden ground truth.

Targets use three classes (train.py): 0 positive, 1 ignore, 2 certified negative. A frame that gets a full-frame ignore
box keeps loss only on its positives and negatives. Boxes are in frame pixels until they are written."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import candidates as cd
import certify as cf
import scorers as sc

CLS_POS, CLS_IGN, CLS_NEG = 0, 1, 2
ENLARGE = 1.5            # ignore region around a remaining candidate (width and height x 1.5)
CONFLICT = 0.3           # overlap at which a candidate conflicts with an admitted positive
DUPLICATE = 0.7          # a second positive this close to an earlier one in the same frame is dropped
VARIANTS = ("duocert", "no_c2c3", "local")


# ----------------------------------------------------------------------------- boxes
def iou_one(b: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(b[0], boxes[:, 0]); y1 = np.maximum(b[1], boxes[:, 1])
    x2 = np.minimum(b[2], boxes[:, 2]); y2 = np.minimum(b[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (b[2] - b[0]) * (b[3] - b[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


def enlarge(b: np.ndarray, factor: float = ENLARGE) -> np.ndarray:
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = (b[2] - b[0]) * factor, (b[3] - b[1]) * factor
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def add_positive(rows: list, b) -> None:
    b = np.asarray(b, float)
    pos = [x for c, x in rows if c == CLS_POS]
    if not pos or iou_one(b, np.array(pos)).max() < DUPLICATE:
        rows.append((CLS_POS, b))


# ----------------------------------------------------------------------------- the round's world
def world_from(ids: list, gts: pd.DataFrame, cands: pd.DataFrame, u, prot: dict) -> tuple[dict, np.ndarray]:
    """Padded candidate and ground-truth arrays, labels Y, W, Z (Equations 1 to 3), coverage score u and features."""
    arr = cd.frame_arrays(ids, cands, gts, prot["Q"])
    lab = cd.labels(arr, prot["tau_p"], prot["tau_n"], prot["tau_c"])
    X = np.zeros(arr["conf"].shape + (len(cd.FEATURES),))
    X[arr["row"], arr["col"]] = cands[cd.FEATURES].to_numpy()
    world = {"conf": arr["conf"], "mask": arr["mask"], "cand": arr["cand"], "gt": arr["gt"], "gt_mask": arr["gt_mask"],
             "Y": lab["Y"], "W": lab["W"], "Z": lab["Z"], "u": np.asarray(u, float)}
    return world, X


def gt_boxes(world: dict, i: int) -> np.ndarray:
    return world["gt"][i][world["gt_mask"][i]]


def cost(dec: np.ndarray, n_audit: int, costs: dict) -> float:
    """Equation (6)."""
    dec = np.asarray(dec)
    return float(costs["c_f"] * n_audit + costs["c_v"] * int(((dec == 2) | (dec == 0)).sum())
                 + costs["c_d"] * int((dec == 1).sum()))


def certify_round(world: dict, X: np.ndarray, prot: dict, rng, fit_seed: int, costs: dict) -> dict:
    """Algorithm 1, steps 2 to 7, for one secret split. The random calls are made in the same order as
    scorers.run_split, so split k here is split k there."""
    N, C = world["conf"].shape
    Q = prot["Q"]
    A, T, P = cf.draw_split(N, prot["n_audit"], prot["triage_share"], rng)
    tri = np.zeros((N, C), bool); tri[T] = True
    tri &= world["mask"]
    ti, tj = np.nonzero(tri)
    pick = sc.most_uncertain(world["conf"][ti, tj], prot["n_check"], rng)
    ti, tj = ti[pick], tj[pick]
    dec = sc.operator(world["Y"][ti, tj], world["W"][ti, tj])
    Xtr = X[ti, tj]
    q_cor, q_tch = sc.fit(Xtr, dec == 2, fit_seed), sc.fit(Xtr, dec >= 1, fit_seed + 1)
    flat = X.reshape(N * C, -1)
    s = (1.0 - q_cor.predict_proba(flat)[:, 1]).reshape(N, C)
    r = q_tch.predict_proba(flat)[:, 1].reshape(N, C)
    slots = cf.make_slots(world["conf"], world["mask"], Q, rng)
    present = slots >= 0
    sv = cf.slot_values(s, slots, np.inf); rv = cf.slot_values(r, slots, np.inf)
    yv = cf.slot_values(world["Y"], slots, False); wv = cf.slot_values(world["W"], slots, False)
    star = rng.integers(0, Q, A.size)
    pos, _ = cf.certify_positives(sv[P], sv[A, star], yv[A, star], prot["alpha"])
    neg, _ = cf.certify_negatives(rv[P], rv[A, star], wv[A, star], prot["gamma"])
    cov, _ = cf.certify_coverage(world["u"][P], world["u"][A], world["Z"][A], prot["beta"])
    m = P.size * Q
    st = {"checked": len(dec), "confirmed": int((dec == 2).sum()), "redrawn": int((dec == 1).sum()),
          "rejected": int((dec == 0).sum()), "pool_frames": len(P), "pool_slots_filled": float(present[P].mean()),
          "cost": cost(dec, len(A), costs)}
    st["c1_fdp"], st["c1_n"] = cf.realised(pos, ~yv[P])
    st["c1_share"] = st["c1_n"] / m
    st["c1_power"] = float((pos & yv[P]).sum()) / max(int(yv[P].sum()), 1)
    clean = present[P] & ~wv[P]
    st["c3_fdp"], st["c3_n"] = cf.realised(neg, wv[P])
    st["c3_share"] = st["c3_n"] / m
    st["c3_power"] = float((neg & clean).sum()) / max(int(clean.sum()), 1)
    z = world["Z"][P]
    st["c2_fdp"], st["c2_n"] = cf.realised(cov, z)
    st["c2_share"] = st["c2_n"] / P.size
    st["c2_power"] = float((cov & ~z).sum()) / max(int((~z).sum()), 1)
    return {"A": A, "T": T, "P": P, "ti": ti, "tj": tj, "dec": dec, "slots": slots, "pos": pos, "neg": neg, "cov": cov,
            "stats": st}


# ----------------------------------------------------------------------------- targets
def _triage_rows(world: dict, res: dict, rows: dict, negatives: bool) -> None:
    for i, j, d in zip(res["ti"], res["tj"], res["dec"]):
        b = world["cand"][i, j]
        if d == 2:
            add_positive(rows[i], b)
        elif d == 1:
            g = gt_boxes(world, i)
            add_positive(rows[i], g[int(np.argmax(iou_one(b, g)))])
        elif negatives:
            rows[i].append((CLS_NEG, b))


def targets_duocert(world: dict, res: dict, variant: str = "duocert") -> tuple[dict, np.ndarray]:
    """Section 6.8. Audit frames: every drone, background elsewhere. Triage frames: confirmed and redrawn boxes,
    rejected boxes as negatives, the rest ignored. Pool frames: admitted boxes (C1) and certified negatives (C3);
    certified covered (C2) frames are background except ignore regions around the remaining candidates, other pool
    frames are ignored. 'no_c2c3' treats every unlabelled region as background; 'local' masks uncertified pool frames
    only around their remaining candidates."""
    assert variant in VARIANTS
    N, C = world["conf"].shape
    Q = res["slots"].shape[1]
    rows = {i: [] for i in range(N)}
    full = np.zeros(N, bool)
    for i in res["A"]:
        for g in gt_boxes(world, i):
            add_positive(rows[i], g)
    _triage_rows(world, res, rows, negatives=variant != "no_c2c3")
    if variant != "no_c2c3":
        full[res["T"]] = True
    for a, i in enumerate(res["P"]):
        adm = [int(res["slots"][i, q]) for q in range(Q) if res["pos"][a, q] and res["slots"][i, q] >= 0]
        for j in adm:
            add_positive(rows[i], world["cand"][i, j])
        if variant == "no_c2c3":
            continue
        pboxes = np.array([x for c, x in rows[i] if c == CLS_POS]).reshape(-1, 4)
        keep = []
        for q in range(Q):
            j = int(res["slots"][i, q])
            if res["neg"][a, q] and j >= 0 and (len(pboxes) == 0 or iou_one(world["cand"][i, j], pboxes).max() < CONFLICT):
                keep.append(j)
        rows[i] += [(CLS_NEG, world["cand"][i, j]) for j in keep]
        remaining = [j for j in range(C) if world["mask"][i, j] and j not in adm and j not in keep]
        if res["cov"][a] or variant == "local":
            rows[i] += [(CLS_IGN, enlarge(world["cand"][i, j])) for j in remaining]
        else:
            full[i] = True
    return rows, full


def targets_labelled(world: dict, frames) -> dict:
    """Fully labelled frames (every drone)."""
    rows = {}
    for i in frames:
        rows[int(i)] = []
        for g in gt_boxes(world, int(i)):
            add_positive(rows[int(i)], g)
    return rows


def targets_b2(world: dict, labelled, base: pd.DataFrame, ids: list, thr: float) -> dict:
    """B2: the labelled frames, and on every other frame of the round the detector's boxes at confidence thr or more
    as positives, with everything else background."""
    rows = targets_labelled(world, labelled)
    by = {f: g for f, g in base[base.conf >= thr].groupby("frame_id")}
    for i, f in enumerate(ids):
        if i in rows:
            continue
        rows[i] = []
        g = by.get(f)
        if g is not None:
            for b in g.sort_values("conf", ascending=False)[cd.BOX].to_numpy():
                add_positive(rows[i], b)
    return rows


def targets_b5(world: dict, res: dict, alpha: float) -> tuple[dict, dict]:
    """B5: conformal labelling moved to boxes. Every candidate of the audit frames is a calibration box with its
    label Y; pool candidates get conformal p-values on 1 - confidence (boxes treated as independent), the Benjamini and
    Hochberg step at level alpha admits boxes, and everything not labelled is background. Same audit and triage labels
    as DuoCert."""
    N, C = world["conf"].shape
    rows = {i: [] for i in range(N)}
    for i in res["A"]:
        for g in gt_boxes(world, i):
            add_positive(rows[i], g)
    _triage_rows(world, res, rows, negatives=False)
    cal = world["mask"][res["A"]]
    s_cal = (1 - world["conf"][res["A"]])[cal]
    null_cal = ~world["Y"][res["A"]][cal]
    pi, pj = np.nonzero(world["mask"][res["P"]])
    s_pool = 1 - world["conf"][res["P"]][pi, pj]
    srt = np.sort(s_cal[null_cal])
    p = (1 + np.searchsorted(srt, s_pool, side="right")) / (len(s_cal) + 1)
    sel = cf.bh(p, alpha)
    for a, j in zip(pi[sel], pj[sel]):
        add_positive(rows[int(res["P"][a])], world["cand"][int(res["P"][a]), j])
    wrong = ~world["Y"][res["P"]][pi, pj]
    fdp, n = cf.realised(sel, wrong)
    return rows, {"b5_fdp": fdp, "b5_n": n, "b5_power": float((sel & ~wrong).sum()) / max(int((~wrong).sum()), 1)}


def targets_r1(world: dict, res: dict) -> dict:
    """R1, oracle admission (privileged): DuoCert's audit and triage labels, every correct candidate of the pool frames
    admitted, everything else background."""
    N, C = world["conf"].shape
    rows = {i: [] for i in range(N)}
    for i in res["A"]:
        for g in gt_boxes(world, i):
            add_positive(rows[i], g)
    _triage_rows(world, res, rows, negatives=False)
    for i in res["P"]:
        order = np.argsort(-world["conf"][i])
        for j in order:
            if world["mask"][i, j] and world["Y"][i, j]:
                add_positive(rows[int(i)], world["cand"][i, j])
    return rows


# ----------------------------------------------------------------------------- label quality on hidden ground truth
def label_quality(world: dict, rows: dict, full: np.ndarray | None, tau_p: float, tau_n: float) -> dict:
    """For the round frames a method trains on: positives and how many are wrong (no one-to-one match to a drone at
    IoU tau_p), negatives that touch a drone, and what happens to every drone of the round: labelled, inside an ignore
    region, trained as background, or on a frame the method does not train on."""
    N = world["conf"].shape[0]
    full = np.zeros(N, bool) if full is None else full
    out = dict(frames_used=len(rows), positives=0, wrong_positives=0, negatives=0, negatives_touching=0,
               full_ignore_frames=int(full[list(rows)].sum()) if rows else 0, ignore_boxes=0,
               drones=int(world["gt_mask"].sum()), drones_labelled=0, drones_ignored=0, drones_background=0)
    for i, rs in rows.items():
        g = gt_boxes(world, i)
        pos = np.array([b for c, b in rs if c == CLS_POS]).reshape(-1, 4)
        neg = np.array([b for c, b in rs if c == CLS_NEG]).reshape(-1, 4)
        ign = np.array([b for c, b in rs if c == CLS_IGN]).reshape(-1, 4)
        out["positives"] += len(pos); out["negatives"] += len(neg); out["ignore_boxes"] += len(ign)
        free = np.ones(len(g), bool)
        for b in pos:
            v = np.where(free, iou_one(b, g), -1.0) if len(g) else np.zeros(0)
            if len(v) and v.max() >= tau_p:
                free[int(v.argmax())] = False
            else:
                out["wrong_positives"] += 1
        out["negatives_touching"] += int(sum((iou_one(b, g) >= tau_n).any() for b in neg)) if len(g) else 0
        for k in np.nonzero(free)[0]:
            cx, cy = (g[k, 0] + g[k, 2]) / 2, (g[k, 1] + g[k, 3]) / 2
            inside = full[i] or any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in ign)
            out["drones_ignored" if inside else "drones_background"] += 1
        out["drones_labelled"] += int((~free).sum())
    out["drones_unused"] = out["drones"] - out["drones_labelled"] - out["drones_ignored"] - out["drones_background"]
    out["share_wrong_positives"] = out["wrong_positives"] / max(out["positives"], 1)
    return out


# ----------------------------------------------------------------------------- writing a training set
def yolo_text(rs: list, full: bool, w: int, h: int) -> str:
    lines = []
    for c, b in rs:
        x1, y1 = max(0.0, float(b[0])), max(0.0, float(b[1]))
        x2, y2 = min(float(w), float(b[2])), min(float(h), float(b[3]))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    if full:
        lines.append(f"{CLS_IGN} 0.5 0.5 1.0 1.0")
    return "\n".join(lines)


def write_round(out_dir: Path, ids: list, frames: pd.DataFrame, rows: dict, full, image_src: Path) -> list[Path]:
    """Writes images (links to the exported round images) and labels for the round frames the method trains on.
    frames holds frame_id, ext, width, height. Returns the image paths."""
    import yolo_io
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    meta = frames.set_index("frame_id")
    paths = []
    for i, rs in sorted(rows.items()):
        f = ids[i]
        stem = yolo_io.file_stem(f)
        ext = meta.loc[f, "ext"]
        img = out_dir / "images" / f"{stem}{ext}"
        if not img.exists():
            img.symlink_to(Path(image_src) / f"{stem}{ext}")
        (out_dir / "labels" / f"{stem}.txt").write_text(
            yolo_text(rs, bool(full[i]) if full is not None else False, int(meta.loc[f, "width"]), int(meta.loc[f, "height"])))
        paths.append(img)
    return paths


def link_labelled(out_dir: Path, src_dir: Path, stems_ext: list) -> list[Path]:
    """Links fully labelled frames exported earlier (seed frames) into a method's training folder, with their labels."""
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    paths = []
    for stem, ext in stems_ext:
        img = out_dir / "images" / f"{stem}{ext}"
        if not img.exists():
            img.symlink_to(Path(src_dir) / "images" / f"{stem}{ext}")
        lab = out_dir / "labels" / f"{stem}.txt"
        if not lab.exists():
            lab.write_text((Path(src_dir) / "labels" / f"{stem}.txt").read_text())
        paths.append(img)
    return paths


def training_list(paths: list, cap: int, rng) -> list:
    """The round's training images: all of them, or a random sample of cap when there are more."""
    paths = sorted(str(p) for p in paths)
    if len(paths) <= cap:
        return paths
    return sorted(np.asarray(paths)[rng.choice(len(paths), cap, replace=False)].tolist())


def b2_threshold(preds: pd.DataFrame, gts: pd.DataFrame, frame_ids, thresholds=(0.3, 0.5, 0.7), iou_thr: float = 0.5):
    """B2's threshold: the one with the highest F1 of the round-1 model's boxes on development frames."""
    import evaluate
    rows = []
    for t in thresholds:
        p, g = evaluate.match_all(preds[preds.conf >= t], gts, frame_ids, iou_thr)
        tp = int(p["tp"].sum())
        prec, rec = tp / max(len(p), 1), tp / max(len(g), 1)
        rows.append({"threshold": t, "boxes": len(p), "correct": tp, "precision": prec, "recall": rec,
                     "f1": 2 * prec * rec / max(prec + rec, 1e-9)})
    table = pd.DataFrame(rows)
    return float(table.loc[table.f1.idxmax(), "threshold"]), table


# ----------------------------------------------------------------------------- figures (600 dpi)
METHOD_NAMES = {"b1": "B1: human labels only", "b2": "B2: naive self-training", "duocert": "DuoCert",
                "no_c2c3": "DuoCert without C2 and C3", "local": "DuoCert, local masking",
                "b5": "B5: box-level conformal", "r1": "R1: oracle admission", "r2": "R2: all labels"}
METHOD_SHORT = {"b1": "B1\nhuman only", "b2": "B2\nself-training", "duocert": "DuoCert", "no_c2c3": "DuoCert\nno C2, C3",
                "local": "DuoCert\nlocal mask", "b5": "B5\nbox conformal", "r1": "R1\noracle", "r2": "R2\nall labels"}
METHOD_COLOURS = {"b1": "#6B6B6B", "b2": "#D98C1F", "duocert": "#2E6DA4", "no_c2c3": "#8FB3D9", "local": "#1B7837",
                  "b5": "#7A5195", "r1": "#3B3B3B", "r2": "#A0A0A0"}


def _style(ax):
    ax.grid(axis="y", color="#E3E6EB", lw=0.5)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(labelsize=8)


def fig_stage1(dev: pd.DataFrame, quality: pd.DataFrame, start_ap: float, path, methods: list):
    """(a) Development AP50 after one round, one dot per seed; (b) what happens to the round's drones in each method's
    training labels; (c) wrong positive labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.1, 1.2, 1.1]})
    xs = np.arange(len(methods))
    names = [METHOD_SHORT[m] for m in methods]
    ax = axes[0]
    for x, m in zip(xs, methods):
        v = dev.loc[dev.method == m, "ap50"].to_numpy()
        ax.bar(x, v.mean(), width=0.62, color=METHOD_COLOURS[m])
        ax.scatter(np.full(len(v), x) + np.linspace(-0.12, 0.12, len(v)), v, s=10, color="#1A1A1A", zorder=3)
        ax.text(x, v.max() + 0.006, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.axhline(start_ap, color="#222222", lw=0.7, ls=(0, (4, 2)))
    ax.text(-0.45, start_ap + 0.002, "round-1 model", ha="left", va="bottom", fontsize=6)
    lo = min(start_ap, dev.ap50.min())
    ax.set_ylim(max(0.0, lo - 0.04), min(1.0, dev.ap50.max() + 0.03))
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("AP50 on the development frames", fontsize=8.5)
    ax.set_title("(a) Detection after one round", fontsize=9, color="#1F3864")
    _style(ax)
    ax = axes[1]
    parts = [("drones_labelled", "Labelled as drone", "#2E6DA4"), ("drones_ignored", "Inside an ignore region", "#9DC3E6"),
             ("drones_background", "Trained as background", "#A93226"), ("drones_unused", "Frame not used", "#D0D0D0")]
    q = quality.groupby("method").mean(numeric_only=True).reindex(methods)
    bottom = np.zeros(len(methods))
    for col, lab, colour in parts:
        v = (q[col] / q["drones"]).to_numpy()
        ax.bar(xs, v, bottom=bottom, width=0.62, color=colour, label=lab)
        for x, b, h in zip(xs, bottom, v):
            if h >= 0.05:
                ax.text(x, b + h / 2, f"{h:.2f}", ha="center", va="center", fontsize=6, color="white" if colour != "#D0D0D0" and colour != "#9DC3E6" else "#1A1A1A")
        bottom += v
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("Share of the round's drones", fontsize=8.5); ax.set_ylim(0, 1.0)
    ax.set_title("(b) The round's drones in the training labels", fontsize=9, color="#1F3864")
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    _style(ax)
    ax = axes[2]
    v = (q["wrong_positives"]).to_numpy()
    ax.bar(xs, v, width=0.62, color=[METHOD_COLOURS[m] for m in methods])
    for x, n, s in zip(xs, v, q["share_wrong_positives"].to_numpy()):
        ax.text(x, n + max(v.max(), 1) * 0.01, f"{n:.0f}\n({s:.3f})", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("Wrong drone labels on the round's frames", fontsize=8.5)
    ax.set_ylim(0, max(v.max(), 1) * 1.25)
    ax.set_title("(c) Wrong drone labels (share)", fontsize=9, color="#1F3864")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_one_round(test: pd.DataFrame, sizes: pd.DataFrame, quality: pd.DataFrame, start: dict, path, methods: list):
    """(a) Test AP50 after one round for every method, one dot per seed; (b) test AP50 on tiny drones; (c) wrong drone
    labels against drones trained as background on the round's frames (mean over seeds)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3), gridspec_kw={"width_ratios": [1.3, 1.3, 1.0]})
    xs = np.arange(len(methods))
    for ax, table, col, title, ref in ((axes[0], test, "ap50", "(a) Test AP50 after one round", start["test_ap50"]),
                                       (axes[1], sizes[sizes.size_group == "tiny"], "ap", "(b) Test AP50, tiny drones", start["test_ap50_tiny"])):
        for x, m in zip(xs, methods):
            v = table.loc[table.method == m, col].to_numpy()
            ax.bar(x, v.mean(), width=0.62, color=METHOD_COLOURS[m])
            ax.scatter(np.full(v.size, x) + np.linspace(-0.12, 0.12, v.size), v, s=9, color="#1A1A1A", zorder=3)
            ax.text(x, v.max() + 0.005, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=6)
        ax.axhline(ref, color="#222222", lw=0.7, ls=(0, (4, 2)))
        ax.text(-0.45, ref + 0.002, "round-1 model", ha="left", va="bottom", fontsize=6)
        vals = table[table.method.isin(methods)][col]
        ax.set_ylim(max(0, min(ref, vals.min()) - 0.05), min(1, vals.max() + 0.04))
        ax.set_xticks(xs); ax.set_xticklabels([METHOD_SHORT[m] for m in methods], fontsize=6.6)
        ax.set_ylabel("AP50 on the test frames", fontsize=8.5)
        ax.set_title(title, fontsize=9, color="#1F3864")
        _style(ax)
    ax = axes[2]
    q = quality.groupby("method").mean(numeric_only=True)
    for m in methods:
        if m not in q.index:
            continue
        ax.scatter(q.loc[m, "drones_background"] / q.loc[m, "drones"], q.loc[m, "share_wrong_positives"], s=38,
                   color=METHOD_COLOURS[m], zorder=3)
        ax.annotate(METHOD_SHORT[m].replace("\n", " "), (q.loc[m, "drones_background"] / q.loc[m, "drones"], q.loc[m, "share_wrong_positives"]),
                    xytext=(4, 3), textcoords="offset points", fontsize=6)
    ax.set_xlabel("Share of the round's drones trained as background", fontsize=8)
    ax.set_ylabel("Share of drone labels that are wrong", fontsize=8)
    ax.set_xlim(left=-0.02); ax.set_ylim(bottom=-0.002)
    ax.set_title("(c) The two kinds of label error", fontsize=9, color="#1F3864")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)
