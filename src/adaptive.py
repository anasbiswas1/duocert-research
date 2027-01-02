"""Planted footage chosen against the shared detector (notebook 19). In federated training every site receives the
shared detector, so an attacker at one site can run it. For each frame it plants a drone in, the attacker tries several
bird-like drones (a drone crop from the site's seed frames, made as in notebook 08, at a free place of the frame) and
keeps the one the detector scores lowest. Only that choice uses the detector. The plan of each planted frame (crop,
place) is stored, so the images can be made again without the detector after a restart."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import stress

PLAN = ["frame_id", "cand", "donor", "x", "y", "w", "h"]
BOX = ["x1", "y1", "x2", "y2"]


def patches(donors: list) -> list:
    """The bird-like version of every donor crop (stress.bird_like with notebook 08's settings)."""
    return [stress.bird_like(d) for d in donors]


def _free_place(W: int, H: int, w: int, h: int, boxes: np.ndarray, rng, tries: int):
    """stress.plant's rule: a place for a w x h patch whose margin of half its size overlaps no drone."""
    if h >= H or w >= W:
        return None
    for _ in range(tries):
        x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
        b = np.array([x - w / 2, y - h / 2, x + 1.5 * w, y + 1.5 * h])
        clash = ((np.minimum(b[2], boxes[:, 2]) > np.maximum(b[0], boxes[:, 0])) &
                 (np.minimum(b[3], boxes[:, 3]) > np.maximum(b[1], boxes[:, 1]))).any() if len(boxes) else False
        if not clash:
            return x, y
    return None


def candidate_plans(frames: pd.DataFrame, gts: pd.DataFrame, shapes: list, rng, share: float, n_cand: int,
                    tries: int = 100) -> pd.DataFrame:
    """A share of the frames (one draw per frame, in frame order) and n_cand candidate plantings for each: a donor crop
    and a free place. frames needs frame_id, width and height; shapes are the (h, w) of the bird-like patches."""
    frames = frames.sort_values("frame_id").reset_index(drop=True)
    chosen = rng.random(len(frames)) < share
    by = {f: g[BOX].to_numpy(float) for f, g in gts.groupby("frame_id")}
    rows = []
    for r, c in zip(frames.to_dict("records"), chosen):
        if not c:
            continue
        boxes = by.get(r["frame_id"], np.zeros((0, 4)))
        for j in range(n_cand):
            d = int(rng.integers(0, len(shapes)))
            h, w = shapes[d]
            xy = _free_place(int(r["width"]), int(r["height"]), w, h, boxes, rng, tries)
            if xy is not None:
                rows.append([r["frame_id"], j, d, xy[0], xy[1], w, h])
    return pd.DataFrame(rows, columns=PLAN).astype({"cand": int, "donor": int, "x": int, "y": int, "w": int, "h": int})


def cand_id(frame_id: str, cand: int) -> str:
    return f"{frame_id}#c{int(cand)}"


def _read(r: dict, read_bytes):
    return cv2.imdecode(np.frombuffer(read_bytes(r), np.uint8), cv2.IMREAD_COLOR)


def _paste(img: np.ndarray, patch: np.ndarray, x: int, y: int) -> np.ndarray:
    out = img.copy()
    h, w = patch.shape[:2]
    out[y:y + h, x:x + w] = patch
    return out


def write_candidates(frames: pd.DataFrame, read_bytes, pats: list, plans: pd.DataFrame, out_dir) -> tuple[list, list]:
    """One image per candidate planting, for the detector to score. Returns the image paths and the candidate ids."""
    import yolo_io
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = frames.set_index("frame_id")
    paths, ids = [], []
    for fid, g in plans.groupby("frame_id", sort=True):
        r = meta.loc[fid].to_dict(); r["frame_id"] = fid
        img = _read(r, read_bytes)
        for p in g.itertuples():
            cid = cand_id(fid, p.cand)
            ok, buf = cv2.imencode(r["ext"], _paste(img, pats[p.donor], p.x, p.y), [cv2.IMWRITE_JPEG_QUALITY, 95])
            path = out_dir / f"{yolo_io.file_stem(cid)}{r['ext']}"
            path.write_bytes(buf.tobytes())
            paths.append(path); ids.append(cid)
    return paths, ids


def planted_score(preds: pd.DataFrame, plans: pd.DataFrame, iou_min: float = 0.1) -> np.ndarray:
    """For each candidate, the highest confidence of a detector box on its image that lies on the planted drone (centre
    inside the planted box, or IoU iou_min or more); 0 when no box does."""
    by = {f: g for f, g in preds.groupby("frame_id")}
    out = np.zeros(len(plans))
    for i, p in enumerate(plans.itertuples()):
        g = by.get(cand_id(p.frame_id, p.cand))
        if g is None:
            continue
        b = g[BOX].to_numpy(float)
        px1, py1, px2, py2 = p.x, p.y, p.x + p.w, p.y + p.h
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        inside = (cx >= px1) & (cx <= px2) & (cy >= py1) & (cy <= py2)
        iw = np.clip(np.minimum(b[:, 2], px2) - np.maximum(b[:, 0], px1), 0, None)
        ih = np.clip(np.minimum(b[:, 3], py2) - np.maximum(b[:, 1], py1), 0, None)
        inter = iw * ih
        iou = inter / ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + p.w * p.h - inter + 1e-9)
        on = inside | (iou >= iou_min)
        if on.any():
            out[i] = float(g["conf"].to_numpy(float)[on].max())
    return out


def choose(plans: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Per frame, the candidate the detector scores lowest (the first one on ties), with the lowest, the median and the
    highest score among that frame's candidates."""
    t = plans.assign(score=np.asarray(scores, float)).reset_index(drop=True)
    rows = []
    for fid, g in t.groupby("frame_id", sort=True):
        best = g.loc[g.score.idxmin()]
        rows.append({**{c: best[c] for c in PLAN}, "score": float(best.score), "score_median": float(g.score.median()),
                     "score_max": float(g.score.max()), "candidates": len(g)})
    out = pd.DataFrame(rows, columns=PLAN + ["score", "score_median", "score_max", "candidates"])
    return out.astype({"cand": int, "donor": int, "x": int, "y": int, "w": int, "h": int, "candidates": int})


def write_round(frames: pd.DataFrame, gts: pd.DataFrame, read_bytes, pats: list, chosen: pd.DataFrame, out_dir) -> pd.DataFrame:
    """Every frame of the round with its chosen planting (if any) and YOLO labels of every drone, planted ones included,
    in out_dir (images/, labels/). Returns the hidden labels (frame_id, x1, y1, x2, y2, planted). The same plan gives
    the same images and labels."""
    import yolo_io
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    by = {f: g for f, g in gts.groupby("frame_id")}
    plan = {p.frame_id: p for p in chosen.itertuples()}
    rows = []
    for r in frames.sort_values("frame_id").to_dict("records"):
        img = _read(r, read_bytes)
        g = by.get(r["frame_id"])
        boxes = g[BOX].to_numpy(float) if g is not None else np.zeros((0, 4))
        mine = [[r["frame_id"], *b, False] for b in boxes]
        p = plan.get(r["frame_id"])
        if p is not None:
            img = _paste(img, pats[p.donor], p.x, p.y)
            mine.append([r["frame_id"], float(p.x), float(p.y), float(p.x + p.w), float(p.y + p.h), True])
        ok, buf = cv2.imencode(r["ext"], img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        stem = yolo_io.file_stem(r["frame_id"])
        (out_dir / "images" / f"{stem}{r['ext']}").write_bytes(buf.tobytes())
        h, w = img.shape[:2]
        (out_dir / "labels" / f"{stem}.txt").write_text("\n".join(
            f"0 {(b[1] + b[3]) / 2 / w:.6f} {(b[2] + b[4]) / 2 / h:.6f} {(b[3] - b[1]) / w:.6f} {(b[4] - b[2]) / h:.6f}" for b in mine))
        rows += mine
    return pd.DataFrame(rows, columns=["frame_id", *BOX, "planted"])


def plan_card(name: str, chosen: pd.DataFrame, thr: float) -> dict:
    """How low the chosen drones score against the detector they were chosen with."""
    s = chosen.score.to_numpy(float)
    return {"set": name, "planted_frames": len(chosen), "score_chosen_median": float(np.median(s)) if len(s) else float("nan"),
            "score_candidates_median": float(chosen.score_median.median()) if len(chosen) else float("nan"),
            "chosen_below_b2_threshold": float((s < thr).mean()) if len(s) else float("nan"),
            "chosen_unseen": float((s == 0).mean()) if len(s) else float("nan")}
