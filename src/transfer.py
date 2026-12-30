"""Transfer to an unseen site (experiment plan v1, E1.4): the detectors trained at S1 are scored, without any training, on
site X, whose videos show drones, birds, airplanes and helicopters, one target class per video, in visible and thermal
light. Measures: drone AP50 overall and by light; the share of drones found; the share of labelled birds called drones;
and boxes per 1,000 frames in the videos that hold no drone."""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate

DRONE = "drone"
OTHERS = ("bird", "airplane", "helicopter")
LIGHTS = ("visible", "thermal")
CONF_POINTS = (0.25, 0.5)
IOU_DRONE = 0.5          # a drone is found by a box at IoU 0.5, as in AP50
IOU_OTHER = 0.3          # a bird (or airplane, helicopter) is called a drone by a box at IoU 0.3, the paper's correct-box overlap


def sample_frames(frames: pd.DataFrame, per_recording: int, rng) -> pd.DataFrame:
    """A fixed random sample of up to per_recording frames from every recording, sorted by frame id."""
    picks = []
    for _, g in frames.sort_values("frame_id").groupby("recording", sort=True):
        idx = np.sort(rng.choice(len(g), min(per_recording, len(g)), replace=False))
        picks.append(g.iloc[idx])
    return pd.concat(picks).sort_values("frame_id").reset_index(drop=True)


def _found_share(preds: pd.DataFrame, gts: pd.DataFrame, ids, thr: float, conf: float) -> float:
    if len(gts[gts.frame_id.isin(set(ids))]) == 0:
        return float("nan")
    p, g = evaluate.match_all(preds[preds.conf >= conf], gts, ids, thr)
    return float(p["tp"].sum()) / len(g)


def measures(preds: pd.DataFrame, boxes: pd.DataFrame, frames: pd.DataFrame, conf_points=CONF_POINTS) -> dict:
    """preds: frame_id, x1, y1, x2, y2, conf. boxes: frame_id, cls, x1, y1, x2, y2 (every class). frames: frame_id,
    modality, video_class."""
    ids = frames.frame_id.tolist()
    drones = boxes[boxes.cls == DRONE]
    birds = boxes[boxes.cls == "bird"]
    out = {"frames": len(frames), "drones": int(drones.frame_id.isin(set(ids)).sum()),
           "birds": int(birds.frame_id.isin(set(ids)).sum())}
    p, g = evaluate.match_all(preds, drones, ids, IOU_DRONE)
    out["ap50_drone"] = evaluate.average_precision(p["tp"].to_numpy(), p["conf"].to_numpy(), len(g))[0]
    for light in LIGHTS:
        sub = frames[frames.modality == light].frame_id.tolist()
        pl, gl = evaluate.match_all(preds, drones, sub, IOU_DRONE)
        out[f"ap50_drone_{light}"] = evaluate.average_precision(pl["tp"].to_numpy(), pl["conf"].to_numpy(), len(gl))[0] \
            if len(gl) else float("nan")
    drone_video = set(frames[frames.video_class == DRONE].frame_id)
    for c in conf_points:
        out[f"drones_found_{c}"] = float(p.loc[p.conf >= c, "tp"].sum()) / max(len(g), 1)
        out[f"birds_called_drone_{c}"] = _found_share(preds, birds, ids, IOU_OTHER, c)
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
