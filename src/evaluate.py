"""Evaluation of a detector on labelled frames: greedy matching in falling confidence, AP at an IoU threshold with
the 101-point interpolation that Ultralytics and COCO use, AP by drone size, and the prediction export (every box
down to a confidence floor, in original frame pixels, one table per checkpoint, site and partition)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SIZE_EDGES = (16.0, 32.0)                       # square root of box area in pixels, as in the dataset cards
SIZE_GROUPS = ("tiny", "small", "medium")       # side < 16, 16 <= side < 32, side >= 32
MIN_DRONES_FOR_AP = 30                          # a size group with fewer drones is shown by its count, not by a bar
AP_X = np.linspace(0.0, 1.0, 101)


def side(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return np.sqrt(np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None))


def size_group(sides: np.ndarray) -> np.ndarray:
    sides = np.asarray(sides, float)
    return np.where(sides < SIZE_EDGES[0], "tiny", np.where(sides < SIZE_EDGES[1], "small", "medium"))


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = side(a)[:, None] ** 2 + side(b)[None, :] ** 2 - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def match_frame(pred: np.ndarray, conf: np.ndarray, gt: np.ndarray, thr: float) -> np.ndarray:
    """Index of the ground-truth box each prediction is matched to (-1 if none). Predictions are visited in falling
    confidence (ties: earlier first); each takes the free ground-truth box it overlaps most, if that IoU is >= thr."""
    out = np.full(len(pred), -1)
    if len(pred) == 0 or len(gt) == 0:
        return out
    m = iou(pred, gt)
    free = np.ones(len(gt), bool)
    for p in np.argsort(-np.asarray(conf, float), kind="stable"):
        v = np.where(free, m[p], -1.0)
        g = int(v.argmax())
        if v[g] >= thr:
            out[p] = g
            free[g] = False
    return out


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated area under the precision envelope (Ultralytics' compute_ap)."""
    recall = np.asarray(recall, float); precision = np.asarray(precision, float)
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    y = np.interp(AP_X, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) * np.diff(AP_X)) / 2.0)


def average_precision(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> tuple[float, float]:
    """AP and the recall reached by all predictions."""
    if n_gt == 0:
        return float("nan"), float("nan")
    if len(tp) == 0:                                    # no prediction: nothing is found (Ultralytics also gives 0)
        return 0.0, 0.0
    order = np.argsort(-np.asarray(conf, float), kind="stable")
    tp = np.asarray(tp, float)[order]
    tpc, fpc = np.cumsum(tp), np.cumsum(1.0 - tp)
    recall = tpc / (n_gt + 1e-16)
    precision = tpc / np.maximum(tpc + fpc, 1e-16)
    return compute_ap(recall, precision), (float(recall[-1]) if len(recall) else 0.0)


def match_all(preds: pd.DataFrame, gts: pd.DataFrame, frame_ids, thr: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matches every frame. preds: frame_id, x1, y1, x2, y2, conf. gts: frame_id, x1, y1, x2, y2. Returns the
    predictions with tp and the size group of the matched box, and the ground truth with its size group."""
    cols = ["x1", "y1", "x2", "y2"]
    frame_ids = list(frame_ids)
    p = preds[preds.frame_id.isin(frame_ids)].reset_index(drop=True)
    g = gts[gts.frame_id.isin(frame_ids)].reset_index(drop=True)
    p_by = p.groupby("frame_id").indices
    g_by = g.groupby("frame_id").indices
    matched_gt = np.full(len(p), -1)
    for fid, pi in p_by.items():
        gi = g_by.get(fid)
        if gi is None:
            continue
        m = match_frame(p.loc[pi, cols].to_numpy(), p.loc[pi, "conf"].to_numpy(), g.loc[gi, cols].to_numpy(), thr)
        matched_gt[pi] = np.where(m >= 0, gi[np.clip(m, 0, None)], -1)
    g = g.assign(group=size_group(side(g[cols].to_numpy())))
    p = p.assign(tp=matched_gt >= 0, own_group=size_group(side(p[cols].to_numpy())),
                 gt_group=np.where(matched_gt >= 0, g["group"].to_numpy()[np.clip(matched_gt, 0, None)] if len(g) else "", ""))
    return p, g


def ap_table(p: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """AP over all drones and by size group. In a size group, a prediction matched to a drone of another group is left
    out, and an unmatched prediction counts as a false positive only if its own size is in the group."""
    rows = []
    for group in ("all",) + SIZE_GROUPS:
        if group == "all":
            use, n_gt = np.ones(len(p), bool), len(g)
        else:
            use = np.where(p["tp"], p["gt_group"] == group, p["own_group"] == group)
            n_gt = int((g["group"] == group).sum())
        ap, rec = average_precision(p.loc[use, "tp"].to_numpy(), p.loc[use, "conf"].to_numpy(), n_gt)
        rows.append({"size_group": group, "drones": n_gt, "predictions": int(use.sum()), "ap": round(ap, 4) if ap == ap else ap,
                     "recall_all_predictions": round(rec, 4) if rec == rec else rec})
    return pd.DataFrame(rows)


def predict_frames(model, image_paths: list, frame_ids: list, imgsz: int, conf: float, iou_nms: float, max_det: int,
                   batch: int, device=None) -> pd.DataFrame:
    """Every predicted box at or above conf, in original frame pixels, for a list of image files."""
    by_path = {str(Path(p)): f for p, f in zip(image_paths, frame_ids)}
    rows = []
    for start in range(0, len(image_paths), batch):
        chunk = [str(x) for x in image_paths[start:start + batch]]
        for r in model.predict(source=chunk, imgsz=imgsz, conf=conf, iou=iou_nms, max_det=max_det, batch=len(chunk),
                               device=device, verbose=False, stream=True):
            fid = by_path[str(Path(r.path))]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
            cf = r.boxes.conf.cpu().numpy().astype(np.float32)
            rows.append(pd.DataFrame({"frame_id": fid, "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2],
                                      "y2": xyxy[:, 3], "conf": cf}))
    if not rows:
        return pd.DataFrame(columns=["frame_id", "x1", "y1", "x2", "y2", "conf"])
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------- figures (600 dpi)
BLUE, ORANGE, GREEN, GREY, BRICK = "#2E6DA4", "#D98C1F", "#1B7837", "#6B6B6B", "#A93226"
SITE_COLOURS = [BLUE, ORANGE, GREEN, GREY, BRICK]


def fig_augmentation(samples, path, names=("Drone (positive)", "Ignore region", "Certified negative")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    n = len(samples)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11.0, 3.35 * rows), squeeze=False)
    style = {0: dict(edgecolor=BLUE, lw=1.4, fill=False),
             1: dict(edgecolor=ORANGE, lw=1.6, facecolor=(0.85, 0.55, 0.12, 0.33), fill=True),
             2: dict(edgecolor=GREEN, lw=1.4, fill=False)}
    for ax, (img, cls, xyxy) in zip(axes.ravel(), samples):
        ax.imshow(img)
        for c, (x1, y1, x2, y2) in sorted(zip(cls, xyxy), key=lambda t: -t[0]):
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, **style[int(c)]))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{int((cls == 0).sum())} drone, {int((cls == 1).sum())} ignore, {int((cls == 2).sum())} negative",
                     fontsize=7.5, pad=4)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    handles = [Patch(edgecolor=BLUE, facecolor="none", lw=1.4, label=names[0]),
               Patch(edgecolor=ORANGE, facecolor=(0.85, 0.55, 0.12, 0.33), lw=1.6, label=names[1]),
               Patch(edgecolor=GREEN, facecolor="none", lw=1.4, label=names[2])]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.07, wspace=0.04, hspace=0.24)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_learning_curve(curve, site_names: dict, path):
    """AP50 of the global model after each FedAvg step on each site's fixed development sample."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for colour, (site, g) in zip(SITE_COLOURS, curve.groupby("site", sort=False)):
        g = g.sort_values("step")
        ax.plot(g["step"], g["ap50"], marker="o", ms=4, lw=1.5, color=colour, label=f"{site} {site_names.get(site, '')}".strip())
    ax.set_xlabel("FedAvg step (0 = common starting model)", fontsize=8.5)
    ax.set_ylabel("AP50 on the development sample", fontsize=8.5)
    ax.set_xticks(sorted(curve["step"].unique()))
    ax.set_ylim(0, 1)
    ax.grid(color="#E3E6EB", lw=0.5)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_dev_ap(table, site_names: dict, path):
    """AP50 of the round-1 global model on each site's development partition, all drones and by size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = ["all", *SIZE_GROUPS]
    labels = {"all": "All drones", "tiny": "Tiny (< 16 px)", "small": "Small (16 to 32 px)", "medium": "Medium (>= 32 px)"}
    sites = list(dict.fromkeys(table["site"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.8 / len(groups)
    for j, (g, colour) in enumerate(zip(groups, [GREY, BRICK, ORANGE, BLUE])):
        rows = [table[(table.site == s) & (table.size_group == g)].iloc[0] for s in sites]
        vals = [r["ap"] if r["drones"] >= MIN_DRONES_FOR_AP else np.nan for r in rows]
        xs = np.arange(len(sites)) + (j - (len(groups) - 1) / 2) * width
        ax.bar(xs, np.nan_to_num(vals), width=width * 0.92, color=colour, label=labels[g])
        for x, v, r in zip(xs, vals, rows):
            ax.text(x, (0 if v != v else v) + 0.015, f"{int(r['drones'])}\ndrones" if v != v else f"{v:.2f}", ha="center",
                    va="bottom", fontsize=5.5 if v != v else 6, color=GREY if v != v else "black")
    ax.set_xticks(np.arange(len(sites)))
    ax.set_xticklabels([f"{s}\n{site_names.get(s, '')}" for s in sites], fontsize=8)
    ax.set_ylabel("AP50 (development partition)", fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", color="#E3E6EB", lw=0.5)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)
