"""M1 candidate builder (plan v2, Section 6.1) and the per-candidate features of M2 (Section 6.3, Equation 8).

The current model runs on every frame with the confidence floor c_low; boxes at or above c_min are the candidates and
the strongest box below c_min gives the coverage score u (Equation 11). Each candidate's stability (Equation 4) is the
mean, over three test-time changes (horizontal flip, image size x 0.83, image size x 1.2), of its best IoU with the
boxes found after the change, mapped back to the frame. The Eigen-CAM share is the part of the first principal
component of the detector's stride-8 feature map that falls inside the box. Image sites have no tracks: track length
is 1, mean track confidence is the box's own confidence, the track residual is 0 and no box is recovered."""
from __future__ import annotations

import numpy as np
import pandas as pd

import certify as cf
import evaluate as ev

TTA = (("flip", 1.0, True), ("scale_0.83", 0.83, False), ("scale_1.2", 1.2, False))
FEATURES = ["conf", "stability", "log_area", "aspect", "track_length", "track_mean_conf", "track_residual",
            "recovered", "cam_share"]
BOX = ["x1", "y1", "x2", "y2"]


def tta_imgsz(imgsz: int, scale: float, stride: int = 32) -> int:
    return max(stride, int(round(imgsz * scale / stride)) * stride)


# ----------------------------------------------------------------------------- detector runs
def detect(model, paths: list, frame_ids: list, imgsz: int, conf: float, iou_nms: float, max_det: int, batch: int,
           device=None, flip: bool = False) -> pd.DataFrame:
    """Every box at or above conf after NMS, in original frame pixels, in input order. With flip, each frame is
    mirrored left to right before the run and the boxes are mirrored back."""
    import cv2
    rows = []
    for start in range(0, len(paths), batch):
        chunk = [str(p) for p in paths[start:start + batch]]
        ids = frame_ids[start:start + batch]
        source = [cv2.flip(cv2.imread(p), 1) for p in chunk] if flip else chunk
        results = model.predict(source=source, imgsz=imgsz, conf=conf, iou=iou_nms, max_det=max_det,
                                batch=len(chunk), device=device, verbose=False)
        for fid, r in zip(ids, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
            if flip:
                w = float(r.orig_shape[1])
                xyxy = np.stack([w - xyxy[:, 2], xyxy[:, 1], w - xyxy[:, 0], xyxy[:, 3]], 1)
            rows.append(pd.DataFrame({"frame_id": fid, "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2],
                                      "y2": xyxy[:, 3], "conf": r.boxes.conf.cpu().numpy().astype(np.float32)}))
    if not rows:
        return pd.DataFrame(columns=["frame_id", *BOX, "conf"])
    return pd.concat(rows, ignore_index=True)


def stability(cands: pd.DataFrame, tta_runs: list[pd.DataFrame]) -> np.ndarray:
    """Equation (4): mean over the test-time changes of each candidate's best IoU with the boxes after the change."""
    kappa = np.zeros(len(cands))
    by_frame = cands.groupby("frame_id").indices
    for run in tta_runs:
        other = run.groupby("frame_id").indices
        for fid, idx in by_frame.items():
            j = other.get(fid)
            if j is None:
                continue
            m = ev.iou(cands.iloc[idx][BOX].to_numpy(), run.iloc[j][BOX].to_numpy())
            kappa[idx] += m.max(1)
    return kappa / max(len(tta_runs), 1)


def letterbox(img, size: int):
    """Resized to fit a size x size square and padded with 114; returns the image, the scale and the padding."""
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    out = np.full((size, size, 3), 114, np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def eigencam(act) -> "torch.Tensor":
    """First principal component of a (C, h, w) activation map, signed to agree with the mean activation and clipped at
    zero (Eigen-CAM, Muhammad and Yeasin, 2020)."""
    import torch
    c, h, w = act.shape
    a = act.reshape(c, h * w).T.float()
    a = a - a.mean(0, keepdim=True)
    _, _, vt = torch.linalg.svd(a, full_matrices=False)
    proj = a @ vt[0]
    mean_act = act.reshape(c, -1).float().mean(0)
    if torch.corrcoef(torch.stack([proj, mean_act]))[0, 1] < 0:
        proj = -proj
    return proj.clamp(min=0).reshape(h, w)


def cam_shares(det_model, paths: list, frame_ids: list, cands: pd.DataFrame, imgsz: int, device: str,
               batch: int = 8) -> np.ndarray:
    """Share of each frame's Eigen-CAM mass inside each candidate box. The map is taken from the feature layer that
    feeds the first (stride 8) input of the detection head."""
    import cv2
    import torch
    import torch.nn.functional as F
    det_model = det_model.to(device).float().eval()
    layer = det_model.model[-1].f[0]
    store = {}
    handle = det_model.model[layer].register_forward_hook(lambda m, i, o: store.__setitem__("act", o.detach()))
    shares = np.zeros(len(cands))
    by_frame = cands.groupby("frame_id").indices
    try:
        for start in range(0, len(paths), batch):
            chunk, ids = paths[start:start + batch], frame_ids[start:start + batch]
            packed = [letterbox(cv2.imread(str(p)), imgsz) for p in chunk]
            x = torch.from_numpy(np.stack([p[0][..., ::-1].transpose(2, 0, 1) for p in packed]).copy())
            with torch.no_grad():
                det_model(x.to(device).float() / 255.0)
            act = store["act"]
            for k, fid in enumerate(ids):
                idx = by_frame.get(fid)
                if idx is None:
                    continue
                cam = F.interpolate(eigencam(act[k])[None, None], size=(imgsz, imgsz), mode="bilinear",
                                    align_corners=False)[0, 0]
                total = float(cam.sum())
                if total <= 0:
                    continue
                _, r, left, top = packed[k]
                b = cands.iloc[idx][BOX].to_numpy() * r + np.array([left, top, left, top])
                b = np.clip(np.round(b), 0, imgsz).astype(int)
                for row, (x1, y1, x2, y2) in zip(idx, b):
                    shares[row] = float(cam[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)].sum()) / total
    finally:
        handle.remove()
    return shares


# ----------------------------------------------------------------------------- candidate table and labels
TAU_AWAY = 0.1      # a weak box overlapping a candidate at this IoU or more says nothing about a missed drone


def coverage_away(base: pd.DataFrame, cands: pd.DataFrame, ids: list, c_min: float, tau_away: float = TAU_AWAY) -> np.ndarray:
    """Coverage score u(x) (Equation 9 of the paper): the strongest weak box (confidence below c_min, from the run at
    c_low) that overlaps no candidate at IoU tau_away or more; 0 if there is none. Weak boxes on top of a candidate are
    near copies of a drone already found, so they are left out. Chosen on the development frames (notebook 05)."""
    weak = base[base.conf < c_min]
    cb = {f: g[BOX].to_numpy(float) for f, g in cands.groupby("frame_id")}
    out = {}
    for f, g in weak.groupby("frame_id"):
        w = g[BOX].to_numpy(float)
        conf = g.conf.to_numpy(float)
        c = cb.get(f)
        keep = np.ones(len(w), bool) if c is None or len(c) == 0 else cf.iou_matrix(w[None], c[None])[0].max(1) < tau_away
        out[f] = float(conf[keep].max()) if keep.any() else 0.0
    return np.array([out.get(f, 0.0) for f in ids])


def build_candidates(base: pd.DataFrame, c_min: float) -> tuple[pd.DataFrame, pd.Series]:
    """Candidates (conf >= c_min) and the coverage score u per frame (Equation 11: the strongest box below c_min)."""
    cands = base[base.conf >= c_min].reset_index(drop=True)
    u = base[base.conf < c_min].groupby("frame_id")["conf"].max()
    return cands, u


def add_features(cands: pd.DataFrame, kappa: np.ndarray, cam: np.ndarray) -> pd.DataFrame:
    w = (cands.x2 - cands.x1).clip(lower=1e-6)
    h = (cands.y2 - cands.y1).clip(lower=1e-6)
    return cands.assign(stability=kappa, log_area=np.log(w * h), aspect=w / h, track_length=1.0,
                        track_mean_conf=cands.conf, track_residual=0.0, recovered=0.0, cam_share=cam)


def frame_arrays(frame_ids: list, cands: pd.DataFrame, gts: pd.DataFrame, min_cols: int) -> dict:
    """Padded arrays, one row per frame: candidate boxes, confidences and mask, and ground-truth boxes and mask;
    row and column of every candidate in the table."""
    pos = {f: i for i, f in enumerate(frame_ids)}
    N = len(frame_ids)
    crow = cands.frame_id.map(pos).to_numpy()
    ccol = cands.groupby("frame_id").cumcount().to_numpy()
    C = max(int(ccol.max()) + 1 if len(cands) else 0, min_cols)
    grow = gts.frame_id.map(pos).to_numpy()
    gcol = gts.groupby("frame_id").cumcount().to_numpy()
    D = max(int(gcol.max()) + 1 if len(gts) else 0, 1)
    out = {"cand": np.zeros((N, C, 4)), "conf": np.zeros((N, C)), "mask": np.zeros((N, C), bool),
           "gt": np.zeros((N, D, 4)), "gt_mask": np.zeros((N, D), bool), "row": crow, "col": ccol}
    out["cand"][crow, ccol] = cands[BOX].to_numpy()
    out["conf"][crow, ccol] = cands.conf.to_numpy()
    out["mask"][crow, ccol] = True
    out["gt"][grow, gcol] = gts[BOX].to_numpy()
    out["gt_mask"][grow, gcol] = True
    return out


def labels(arr: dict, tau_p: float, tau_n: float, tau_c: float) -> dict:
    """Equations (1) to (3) on the padded arrays."""
    iou = cf.iou_matrix(arr["cand"], arr["gt"])
    return {"Y": cf.label_correct(iou, arr["conf"], arr["mask"], arr["gt_mask"], tau_p),
            "W": cf.label_touch(iou, arr["mask"], arr["gt_mask"], tau_n),
            "Z": cf.frame_uncovered(iou, arr["mask"], arr["gt_mask"], tau_c), "iou": iou}


def recall_ceiling(arr: dict, lab: dict, Q: int, tau_c: float, floor_arr: dict | None = None) -> pd.DataFrame:
    """Share of drones that have a candidate with IoU >= tau_c, and that have one among the Q most confident
    candidates of their frame, by drone size; optionally also with every box down to c_low."""
    iou, mask, conf = lab["iou"], arr["mask"], arr["conf"]
    rank = np.argsort(np.argsort(-np.where(mask, conf, -np.inf), axis=1, kind="stable"), axis=1, kind="stable")
    in_top = mask & (rank < Q)
    hit_any = ((iou >= tau_c) & mask[:, :, None]).any(1)[arr["gt_mask"]]
    hit_top = ((iou >= tau_c) & in_top[:, :, None]).any(1)[arr["gt_mask"]]
    sides = ev.side(arr["gt"][arr["gt_mask"]])
    groups = ev.size_group(sides)
    hit_floor = None
    if floor_arr is not None:
        fi = cf.iou_matrix(floor_arr["cand"], floor_arr["gt"])
        hit_floor = ((fi >= tau_c) & floor_arr["mask"][:, :, None]).any(1)[floor_arr["gt_mask"]]
    rows = []
    for g in ("all",) + ev.SIZE_GROUPS:
        sel = np.ones(len(groups), bool) if g == "all" else groups == g
        row = {"size_group": g, "drones": int(sel.sum()),
               "share_with_candidate": float(hit_any[sel].mean()) if sel.any() else np.nan,
               "share_in_top_q": float(hit_top[sel].mean()) if sel.any() else np.nan}
        if hit_floor is not None:
            row["share_with_box_at_c_low"] = float(hit_floor[sel].mean()) if sel.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- one round, end to end
def build_round(model_path, paths: list, ids: list, cand_dir, imgsz: int, prot: dict, batch: int, device,
                log=print) -> tuple[pd.DataFrame, np.ndarray]:
    """Detector runs (base at c_low, three test-time changes at c_min), stability, Eigen-CAM share and coverage score
    (coverage_away) for one model and one chunk of frames. Every run and the candidate table are cached under cand_dir with the
    model's weight hash; a rerun with the same model reads them back."""
    import json
    from pathlib import Path

    from ultralytics import YOLO

    import train
    cand_dir = Path(cand_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)
    h = train.load_state(model_path)[1]["state_hash"]
    model = YOLO(str(model_path))
    runs = {}
    for name, scale, flip in (("base", 1.0, False),) + TTA:
        pq, meta = cand_dir / f"{name}.parquet", cand_dir / f"{name}.json"
        size = tta_imgsz(imgsz, scale)
        conf = prot["c_low"] if name == "base" else prot["c_min"]
        want = {"state_hash": h, "imgsz": size, "conf": conf, "flip": flip, "frames": len(ids)}
        if not (pq.exists() and meta.exists() and json.loads(meta.read_text()) == want):
            detect(model, paths, ids, size, conf, 0.7, 300, batch, device, flip).to_parquet(pq, index=False)
            meta.write_text(json.dumps(want))
        runs[name] = pd.read_parquet(pq)
        log(f"{name}: image size {size}, {len(runs[name])} boxes at confidence {conf} or more")
    table_pq, table_meta = cand_dir / "candidates.parquet", cand_dir / "candidates.json"
    want = {"state_hash": h, "c_min": prot["c_min"], "c_low": prot["c_low"], "imgsz": imgsz, "frames": len(ids)}
    if not (table_pq.exists() and table_meta.exists() and json.loads(table_meta.read_text()) == want):
        cands, u = build_candidates(runs["base"], prot["c_min"])
        kappa = stability(cands, [runs[n] for n, _, _ in TTA])
        cam = cam_shares(YOLO(str(model_path)).model, paths, ids, cands, imgsz, device, batch=8)
        add_features(cands, kappa, cam).to_parquet(table_pq, index=False)
        pd.DataFrame({"frame_id": ids, "u": [float(u.get(f, 0.0)) for f in ids]}).to_parquet(cand_dir / "coverage_score.parquet",
                                                                                           index=False)
        table_meta.write_text(json.dumps(want))
    cands = pd.read_parquet(table_pq)
    u = coverage_away(runs["base"], cands, ids, prot["c_min"], prot.get("tau_away", TAU_AWAY))
    return cands, u
