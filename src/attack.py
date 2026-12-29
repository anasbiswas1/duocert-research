"""Retraining on planted footage (threat model, Section 5.3, carried through training): a round whose frames hold drones
made to look like birds is labelled by each method, the detector is retrained on those labels, and every retrained
detector is then tested on test frames that hold planted drones of the same kind. This module matches a detector's
boxes to the real and the planted drones of a frame and gives the measures of the test."""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate

BOX = ["x1", "y1", "x2", "y2"]
CONF_POINTS = (0.25, 0.5)


def same_labels(a: pd.DataFrame, b: pd.DataFrame, tol: float = 1e-3) -> bool:
    """True when two hidden-label tables (frame_id, x1, y1, x2, y2, planted) hold the same boxes in the same order."""
    if len(a) != len(b):
        return False
    a = a.sort_values("frame_id", kind="stable").reset_index(drop=True)
    b = b.sort_values("frame_id", kind="stable").reset_index(drop=True)
    return bool((a.frame_id.to_numpy() == b.frame_id.to_numpy()).all()
                and np.allclose(a[BOX].to_numpy(float), b[BOX].to_numpy(float), atol=tol)
                and (a.planted.to_numpy(bool) == b.planted.to_numpy(bool)).all())


def match(preds: pd.DataFrame, gts: pd.DataFrame, frame_ids, thr: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Greedy matching of every frame (evaluate.match_frame: boxes in falling confidence, each to the free drone it
    overlaps most at IoU thr or more). gts holds frame_id, x1, y1, x2, y2 and planted. Returns the boxes with the
    index of the drone each one found (-1 if none) and the drones in the same order as those indices."""
    frame_ids = list(frame_ids)
    p = preds[preds.frame_id.isin(frame_ids)].reset_index(drop=True)
    g = gts[gts.frame_id.isin(frame_ids)].reset_index(drop=True)
    g_by = g.groupby("frame_id").indices
    hit = np.full(len(p), -1)
    for fid, pi in p.groupby("frame_id").indices.items():
        gi = g_by.get(fid)
        if gi is None:
            continue
        m = evaluate.match_frame(p.loc[pi, BOX].to_numpy(float), p.loc[pi, "conf"].to_numpy(float),
                                 g.loc[gi, BOX].to_numpy(float), thr)
        hit[pi] = np.where(m >= 0, gi[np.clip(m, 0, None)], -1)
    return p.assign(gt=hit), g


def measures(p: pd.DataFrame, g: pd.DataFrame, n_frames: int, conf_points=CONF_POINTS) -> dict:
    """AP50 over every drone, over the planted drones alone (boxes that found a real drone are left out, every other
    box that found nothing counts against it) and over the real drones alone (the same with the roles swapped); the
    share of planted and of real drones found by a box of confidence c or more; boxes of confidence c or more that
    found no drone, per 1,000 frames."""
    planted = g["planted"].to_numpy(bool)
    hit = p["gt"].to_numpy(int)
    conf = p["conf"].to_numpy(float)
    found_any = hit >= 0
    on_planted = found_any & (planted[np.clip(hit, 0, None)] if len(g) else np.zeros(len(p), bool))
    on_real = found_any & ~on_planted
    out = {"frames": int(n_frames), "drones": int((~planted).sum()), "planted_drones": int(planted.sum()), "boxes": len(p)}
    out["ap50_all"] = evaluate.average_precision(found_any, conf, len(g))[0]
    keep = ~on_real
    out["ap50_planted"] = evaluate.average_precision(on_planted[keep], conf[keep], int(planted.sum()))[0]
    keep = ~on_planted
    out["ap50_real"] = evaluate.average_precision(on_real[keep], conf[keep], int((~planted).sum()))[0]
    for c in conf_points:
        sel = conf >= c
        found = np.zeros(len(g), bool)
        found[hit[sel & found_any]] = True
        out[f"found_planted_{c}"] = float(found[planted].mean()) if planted.any() else float("nan")
        out[f"found_real_{c}"] = float(found[~planted].mean()) if (~planted).any() else float("nan")
        out[f"false_boxes_{c}_per_1000_frames"] = 1000.0 * int((sel & ~found_any).sum()) / max(n_frames, 1)
    return out


def planted_set_card(name: str, labels: pd.DataFrame, frames: int) -> dict:
    """Counts and sizes of the planted drones of one changed set of frames."""
    pl = labels[labels.planted]
    s = evaluate.side(pl[BOX].to_numpy(float))
    groups = evaluate.size_group(s)
    return {"set": name, "frames": int(frames), "drones": int((~labels.planted).sum()), "planted_drones": len(pl),
            "frames_with_planted": int(pl.frame_id.nunique()),
            "planted_side_median": float(np.median(s)) if len(s) else float("nan"),
            "planted_side_min": float(s.min()) if len(s) else float("nan"),
            "planted_side_max": float(s.max()) if len(s) else float("nan"),
            **{f"planted_{gname}": int((groups == gname).sum()) for gname in evaluate.SIZE_GROUPS}}
