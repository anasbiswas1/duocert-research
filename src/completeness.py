"""Annotation completeness check (plan v2, Section 7.1).

For each site, config.COMPLETENESS_FRAMES frames are drawn at random. An open-vocabulary detector prompted for drones
screens them; a confident detection that overlaps no labelled box (of any class) is flagged as a possible unlabelled
drone and drawn on a review sheet. The screen's recall on the labelled drones of the same frames is reported, so that
the absence of flags can be judged against how much the screen sees.

Verdict per site: single-target annotation formats cannot record a second drone, so only certificate C1 runs there.
A multi-box site runs C1, C2 and C3 when the screen flags nothing and finds at least config.SCREEN["min_recall"] of
the labelled drones; with flags, or with a weaker screen, it runs C1 until the frames are reviewed by eye.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

import config


def sample(frames: pd.DataFrame, site: str, n: int | None = None) -> pd.DataFrame:
    n = config.COMPLETENESS_FRAMES if n is None else n
    rng = np.random.default_rng(config.SEED + sum(map(ord, site)))
    idx = rng.choice(len(frames), size=min(n, len(frames)), replace=False)
    return frames.iloc[np.sort(idx)].reset_index(drop=True)


class YoloeScreen:
    """YOLOE with text prompts. Weights and the text encoder are fetched into config.MODELS."""

    def __init__(self, cfg: dict | None = None):
        from ultralytics import YOLOE
        self.cfg = dict(config.SCREEN if cfg is None else cfg)
        config.MODELS.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        os.chdir(config.MODELS)                       # downloads land here, never in the repository
        try:
            self.model = YOLOE(self.cfg["model"])
            names = list(self.cfg["prompts"])
            self.model.set_classes(names, self.model.get_text_pe(names))
        finally:
            os.chdir(cwd)

    def __call__(self, images: list) -> list:
        res = self.model.predict(images, conf=self.cfg["conf"], imgsz=self.cfg["imgsz"], verbose=False)
        out = []
        for r in res:
            b = r.boxes
            if b is None or len(b) == 0:
                out.append(np.zeros((0, 5), dtype=float))
            else:
                out.append(np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], axis=1))
        return out


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def ioa_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Share of each box in a that lies inside each box in b."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(area_a[:, None], 1e-9)


def covered(det: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """covered[i, j]: detection i is labelled box j (IoU at least iou_labelled, or detection mostly inside the box,
    which happens when a labelled box is drawn loosely around a small drone)."""
    return (iou_matrix(det, lab) >= config.SCREEN["iou_labelled"]) | \
        (ioa_matrix(det, lab) >= config.SCREEN["ioa_labelled"])


def _nms(d: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Prompts overlap (drone, quadcopter, ...), so one object can be detected once per prompt."""
    if len(d) == 0:
        return d
    d = d[np.argsort(-d[:, 4])]
    keep = []
    for i in range(len(d)):
        if all(iou_matrix(d[i:i + 1, :4], d[j:j + 1, :4])[0, 0] < thr for j in keep):
            keep.append(i)
    return d[keep]


def size_bin(side: float) -> str:
    return "tiny (< 16 px)" if side < 16 else ("small (16 to 32 px)" if side < 32 else "medium and large (>= 32 px)")


def screen(site: str, frames: pd.DataFrame, boxes: pd.DataFrame, detector, read_image, batch: int = 8):
    """Returns (flags, recall rows, summary). flags: one row per flagged detection."""
    cfg = config.SCREEN
    by_frame = {k: g for k, g in boxes[boxes.frame_id.isin(frames.frame_id)].groupby("frame_id")}
    flags, rec_rows = [], []
    for s in range(0, len(frames), batch):
        chunk = frames.iloc[s:s + batch]
        ims = [read_image(r) for _, r in chunk.iterrows()]
        dets = detector(ims)
        for (_, row), im, d in zip(chunk.iterrows(), ims, dets):
            d = _nms(np.asarray(d, dtype=float).reshape(-1, 5))
            d = d[(d[:, 2] - d[:, 0] >= cfg["min_side"]) & (d[:, 3] - d[:, 1] >= cfg["min_side"])]
            g = by_frame.get(row.frame_id)
            lab_all = g[["x1", "y1", "x2", "y2"]].to_numpy(float) if g is not None else np.zeros((0, 4))
            lab_drone = g[g.cls == config.DRONE][["x1", "y1", "x2", "y2"]].to_numpy(float) if g is not None \
                else np.zeros((0, 4))
            cov = covered(d[:, :4], lab_all)
            for k in range(len(d)):
                if cov.shape[1] == 0 or not cov[k].any():
                    flags.append({"site": site, "frame_id": row.frame_id, "x1": d[k, 0], "y1": d[k, 1],
                                  "x2": d[k, 2], "y2": d[k, 3], "conf": d[k, 4]})
            cov_d = covered(d[:, :4], lab_drone)
            for k in range(len(lab_drone)):
                side = float(np.sqrt((lab_drone[k, 2] - lab_drone[k, 0]) * (lab_drone[k, 3] - lab_drone[k, 1])))
                rec_rows.append({"site": site, "size": size_bin(side), "found": bool(cov_d.shape[0] and cov_d[:, k].any())})
    flags = pd.DataFrame(flags, columns=["site", "frame_id", "x1", "y1", "x2", "y2", "conf"])
    rec = pd.DataFrame(rec_rows, columns=["site", "size", "found"])
    multi = config.SITES[site]["multi_box"]
    n_flag_frames = int(flags.frame_id.nunique())
    recall = float(rec.found.mean()) if len(rec) else 0.0
    if site in config.COMPLETENESS_REVIEW:
        verdict, certs = "reviewed by eye", config.COMPLETENESS_REVIEW[site]["certificates"]
    elif not multi:
        verdict, certs = "single-target annotation format", "C1"
    elif n_flag_frames:
        verdict, certs = "flagged frames await visual review", "C1 (C2 and C3 after review)"
    elif recall >= cfg["min_recall"]:
        verdict, certs = "no unlabelled drone among the screen's detections", "C1, C2, C3"
    else:
        verdict, certs = "no flag, but the screen finds too few labelled drones to judge", "C1 (C2 and C3 after review)"
    summary = {"site": site, "name": config.SITES[site]["name"], "frames_checked": int(len(frames)),
               "labelled_drones": int(len(rec)), "screen_recall": recall if len(rec) else float("nan"),
               **{f"screen_recall_{b.split(' ')[0]}": (float(rec[rec["size"] == b].found.mean())
                                                        if (rec["size"] == b).any() else float("nan"))
                  for b in ("tiny (< 16 px)", "small (16 to 32 px)", "medium and large (>= 32 px)")},
               "detections_flagged": int(len(flags)), "frames_flagged": n_flag_frames,
               "multi_box_format": bool(multi), "verdict": verdict, "certificates": certs,
               "review_note": config.COMPLETENESS_REVIEW.get(site, {}).get("note", "")}
    return flags, rec, summary


def review_sheet(site: str, flags: pd.DataFrame, boxes: pd.DataFrame, frames: pd.DataFrame, read_image, path: Path,
                 tile: int = 256, cols: int = 8) -> int:
    """Crops around flagged detections (red) with labelled boxes (green); returns the number of tiles drawn. Frames
    are read again from the store, so full-resolution images are never held for the whole sample."""
    from PIL import Image, ImageDraw
    import cv2
    f = flags.sort_values("conf", ascending=False).head(config.SCREEN["max_sheet"])
    if f.empty:
        return 0
    rows = (len(f) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 18)), "white")
    draw_s = ImageDraw.Draw(sheet)
    rows_by_id = frames.set_index("frame_id")
    cache = {}
    for n, (_, fl) in enumerate(f.iterrows()):
        if fl.frame_id not in cache:
            cache = {fl.frame_id: read_image(rows_by_id.loc[fl.frame_id].to_dict() | {"frame_id": fl.frame_id})}
        im = cache[fl.frame_id]
        h, w = im.shape[:2]
        cx, cy = (fl.x1 + fl.x2) / 2, (fl.y1 + fl.y2) / 2
        side = max(96.0, 4 * max(fl.x2 - fl.x1, fl.y2 - fl.y1))
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(w, x0 + side)), int(min(h, y0 + side))
        crop = Image.fromarray(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        sx, sy = tile / max(1, x1 - x0), tile / max(1, y1 - y0)
        crop = crop.resize((tile, tile))
        d = ImageDraw.Draw(crop)
        for _, b in boxes[boxes.frame_id == fl.frame_id].iterrows():
            d.rectangle([(b.x1 - x0) * sx, (b.y1 - y0) * sy, (b.x2 - x0) * sx, (b.y2 - y0) * sy], outline=(0, 200, 0), width=2)
        d.rectangle([(fl.x1 - x0) * sx, (fl.y1 - y0) * sy, (fl.x2 - x0) * sx, (fl.y2 - y0) * sy], outline=(230, 0, 0), width=2)
        r, c = divmod(n, cols)
        sheet.paste(crop, (c * tile, r * (tile + 18)))
        label = f"{fl.frame_id.split('/', 1)[1][-28:]}  {fl.conf:.2f}"
        draw_s.text((c * tile + 3, r * (tile + 18) + tile + 3), label, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=88)
    return len(f)


def review_grids(site: str, frames: pd.DataFrame, boxes: pd.DataFrame, read_image, out_dir: Path) -> list[Path]:
    """Frames for review by eye, with labelled boxes drawn in green: config.SCREEN["review_frames"] frames of the
    screened sample, config.SCREEN["review_per_sheet"] per sheet, each config.SCREEN["review_width"] pixels wide."""
    from PIL import Image, ImageDraw
    import cv2
    cfg = config.SCREEN
    rng = np.random.default_rng(config.SEED + 7 + sum(map(ord, site)))     # a random subset of the screened sample
    f = frames.iloc[np.sort(rng.choice(len(frames), size=min(cfg["review_frames"], len(frames)), replace=False))]
    per, width, paths = cfg["review_per_sheet"], cfg["review_width"], []
    cols = 2
    for k in range(0, len(f), per):
        chunk = f.iloc[k:k + per]
        tiles = []
        for _, row in chunk.iterrows():
            im = read_image(row)
            h, w = im.shape[:2]
            sc = width / w
            tile = Image.fromarray(cv2.cvtColor(cv2.resize(im, (width, int(round(h * sc)))), cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(tile)
            for _, b in boxes[boxes.frame_id == row.frame_id].iterrows():
                d.rectangle([b.x1 * sc - 3, b.y1 * sc - 3, b.x2 * sc + 3, b.y2 * sc + 3], outline=(0, 220, 0), width=2)
            d.text((4, 4), row.frame_id.split("/", 1)[1][-40:], fill=(255, 255, 0))
            tiles.append(tile)
        th = max(t.size[1] for t in tiles)
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * width, rows * th), "black")
        for n, t in enumerate(tiles):
            r, c = divmod(n, cols)
            sheet.paste(t, (c * width, r * th))
        p = out_dir / f"00_review_{site}_{k // per + 1:02d}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(p, quality=90)
        paths.append(p)
    return paths
