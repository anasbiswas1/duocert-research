"""Transfer to an unseen site (experiment plan v1, E1.4): the detectors trained at S1 are scored, without any training, on
site X, whose videos show drones, birds, airplanes and helicopters, one target class per video, in visible and thermal
light. Measures: drone AP overall and by light; the share of drones found; the share of labelled birds called drones;
and boxes per 1,000 frames in the videos that hold no drone. A box hits a target when its centre lies inside the target's
label box (centre rule, the main rule, because site X labels are loose), or at IoU 0.5 (drones) or 0.3 (birds) under the
overlap rule."""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate

DRONE = "drone"
OTHERS = ("bird", "airplane", "helicopter")
LIGHTS = ("visible", "thermal")
CONF_POINTS = (0.25, 0.5)
IOU_DRONE = 0.5          # overlap rule: a drone is found by a box at IoU 0.5, as in AP50
IOU_OTHER = 0.3          # overlap rule: a bird is called a drone by a box at IoU 0.3, the paper's correct-box overlap
# Site X labels box each target loosely (labels about twice the width and height of the detector's box on the same target,
# reports/13b_box_sizes.csv), so the main rule is the centre rule: a target is hit by a box whose centre lies inside its label.


def sample_frames(frames: pd.DataFrame, per_recording: int, rng) -> pd.DataFrame:
    """A fixed random sample of up to per_recording frames from every recording, sorted by frame id."""
    picks = []
    for _, g in frames.sort_values("frame_id").groupby("recording", sort=True):
        idx = np.sort(rng.choice(len(g), min(per_recording, len(g)), replace=False))
        picks.append(g.iloc[idx])
    return pd.concat(picks).sort_values("frame_id").reset_index(drop=True)


def match_centre_frame(pred: np.ndarray, conf: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Index of the label box each box is matched to (-1 if none). Boxes are visited in falling confidence (ties: earlier
    first); each takes the free label box that contains its centre, the one whose centre is nearest if several do."""
    out = np.full(len(pred), -1)
    if len(pred) == 0 or len(gt) == 0:
        return out
    cx, cy = (pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2
    gx, gy = (gt[:, 0] + gt[:, 2]) / 2, (gt[:, 1] + gt[:, 3]) / 2
    free = np.ones(len(gt), bool)
    for p in np.argsort(-np.asarray(conf, float), kind="stable"):
        inside = free & (gt[:, 0] <= cx[p]) & (cx[p] <= gt[:, 2]) & (gt[:, 1] <= cy[p]) & (cy[p] <= gt[:, 3])
        if inside.any():
            d = np.where(inside, np.hypot(gx - cx[p], gy - cy[p]), np.inf)
            g = int(d.argmin())
            out[p] = g
            free[g] = False
    return out


def match_all(preds: pd.DataFrame, gts: pd.DataFrame, frame_ids, rule: str = "centre", thr: float = IOU_DRONE):
    """evaluate.match_all with the centre rule (rule='centre') or the overlap rule at IoU thr (rule='iou')."""
    if rule == "iou":
        return evaluate.match_all(preds, gts, frame_ids, thr)
    cols = ["x1", "y1", "x2", "y2"]
    frame_ids = list(frame_ids)
    p = preds[preds.frame_id.isin(frame_ids)].reset_index(drop=True)
    g = gts[gts.frame_id.isin(frame_ids)].reset_index(drop=True)
    g_by = g.groupby("frame_id").indices
    tp = np.zeros(len(p), bool)
    for fid, pi in p.groupby("frame_id").indices.items():
        gi = g_by.get(fid)
        if gi is None:
            continue
        m = match_centre_frame(p.loc[pi, cols].to_numpy(float), p.loc[pi, "conf"].to_numpy(float), g.loc[gi, cols].to_numpy(float))
        tp[pi] = m >= 0
    return p.assign(tp=tp), g


def _found_share(preds: pd.DataFrame, gts: pd.DataFrame, ids, conf: float, rule: str, thr: float) -> float:
    if len(gts[gts.frame_id.isin(set(ids))]) == 0:
        return float("nan")
    p, g = match_all(preds[preds.conf >= conf], gts, ids, rule, thr)
    return float(p["tp"].sum()) / len(g)


def measures(preds: pd.DataFrame, boxes: pd.DataFrame, frames: pd.DataFrame, conf_points=CONF_POINTS, rule: str = "centre") -> dict:
    """preds: frame_id, x1, y1, x2, y2, conf. boxes: frame_id, cls, x1, y1, x2, y2 (every class). frames: frame_id,
    modality, video_class. rule: 'centre' (a box hits a target when its centre lies inside the label box) or 'iou'
    (IoU 0.5 for drones, 0.3 for birds)."""
    ids = frames.frame_id.tolist()
    drones = boxes[boxes.cls == DRONE]
    birds = boxes[boxes.cls == "bird"]
    out = {"frames": len(frames), "drones": int(drones.frame_id.isin(set(ids)).sum()),
           "birds": int(birds.frame_id.isin(set(ids)).sum())}
    ap = "ap_drone" if rule == "centre" else "ap50_drone"
    p, g = match_all(preds, drones, ids, rule, IOU_DRONE)
    out[ap] = evaluate.average_precision(p["tp"].to_numpy(), p["conf"].to_numpy(), len(g))[0]
    for light in LIGHTS:
        sub = frames[frames.modality == light].frame_id.tolist()
        pl, gl = match_all(preds, drones, sub, rule, IOU_DRONE)
        out[f"{ap}_{light}"] = evaluate.average_precision(pl["tp"].to_numpy(), pl["conf"].to_numpy(), len(gl))[0] \
            if len(gl) else float("nan")
    drone_video = set(frames[frames.video_class == DRONE].frame_id)
    for c in conf_points:
        out[f"drones_found_{c}"] = float(p.loc[p.conf >= c, "tp"].sum()) / max(len(g), 1)
        out[f"birds_called_drone_{c}"] = _found_share(preds, birds, ids, c, rule, IOU_OTHER)
        wrong = p[(p.conf >= c) & ~p["tp"] & p.frame_id.isin(drone_video)]
        out[f"false_boxes_drone_videos_{c}_per_1000"] = 1000.0 * len(wrong) / max(len(drone_video), 1)
        other_frames = frames[frames.video_class.isin(OTHERS)]
        hits = preds[(preds.conf >= c) & preds.frame_id.isin(set(other_frames.frame_id))]
        out[f"boxes_non_drone_videos_{c}_per_1000"] = 1000.0 * len(hits) / max(len(other_frames), 1)
        for k in OTHERS:
            fk = set(frames[frames.video_class == k].frame_id)
            nk = int(preds[(preds.conf >= c) & preds.frame_id.isin(fk)].shape[0])
            out[f"boxes_{k}_videos_{c}_per_1000"] = 1000.0 * nk / max(len(fk), 1) if fk else float("nan")
    return out


def sample_card(frames: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """Frames and boxes of the sample by video class and light."""
    b = boxes[boxes.frame_id.isin(set(frames.frame_id))].merge(frames[["frame_id", "modality", "video_class"]], on="frame_id")
    rows = []
    for (k, light), g in frames.groupby(["video_class", "modality"]):
        bb = b[(b.video_class == k) & (b.modality == light)]
        side = evaluate.side(bb[["x1", "y1", "x2", "y2"]].to_numpy(float))
        rows.append({"video_class": k, "light": light, "recordings": int(g.recording.nunique()), "frames": len(g),
                     "boxes": len(bb), "box_side_median": float(np.median(side)) if len(side) else float("nan")})
    return pd.DataFrame(rows)


def box_sizes(preds: pd.DataFrame, boxes: pd.DataFrame, frames: pd.DataFrame, conf: float = 0.1, near: float = 10.0) -> pd.DataFrame:
    """For every label box with a box of confidence conf or more whose centre is within near pixels of the label's
    centre: the label's and the box's width and height, their ratios and IoU; medians by target class and light."""
    meta = frames.set_index("frame_id")
    pb = {f: g[["x1", "y1", "x2", "y2", "conf"]].to_numpy(float) for f, g in preds[preds.conf >= conf].groupby("frame_id")}
    rows = []
    for r in boxes[boxes.frame_id.isin(set(frames.frame_id))].itertuples():
        P = pb.get(r.frame_id)
        if P is None:
            continue
        gt = np.array([r.x1, r.y1, r.x2, r.y2], float)
        d = np.hypot((P[:, 0] + P[:, 2]) / 2 - (gt[0] + gt[2]) / 2, (P[:, 1] + P[:, 3]) / 2 - (gt[1] + gt[3]) / 2)
        k = int(d.argmin())
        if d[k] > near:
            continue
        q = P[k]
        rows.append({"cls": r.cls, "light": meta.loc[r.frame_id, "modality"], "label_w": gt[2] - gt[0], "label_h": gt[3] - gt[1],
                     "box_w": q[2] - q[0], "box_h": q[3] - q[1], "iou": float(evaluate.iou(gt[None], q[None, :4])[0, 0]), "conf": q[4]})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["width_ratio"], t["height_ratio"] = t.box_w / t.label_w, t.box_h / t.label_h
    agg = t.groupby(["cls", "light"]).agg(targets=("iou", "size"), label_w=("label_w", "median"), label_h=("label_h", "median"),
                                          box_w=("box_w", "median"), box_h=("box_h", "median"), width_ratio=("width_ratio", "median"),
                                          height_ratio=("height_ratio", "median"), iou=("iou", "median"), conf=("conf", "median"))
    return agg.reset_index()
