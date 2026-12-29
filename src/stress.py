"""Stress tests at audit-replay level (plan v2, Section 7.7, Stage 4, on one site): drones made to look like birds are
planted in a round's frames, or the whole round is shifted by fog or low light, before the secret audit is drawn.
Planted drones are real drone crops from the same site's seed frames, shrunk, blurred and lowered in contrast, and
their boxes join the hidden labels."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

VARIANTS = ("planted", "fog", "low_light")


def fog(img: np.ndarray, t: float = 0.45, airlight: float = 200.0) -> np.ndarray:
    out = img.astype(np.float32) * (1 - t) + airlight * t
    return np.clip(cv2.GaussianBlur(out, (0, 0), 1.0), 0, 255).astype(np.uint8)


def low_light(img: np.ndarray, rng, gamma: float = 2.2, gain: float = 0.6, noise: float = 6.0) -> np.ndarray:
    x = (img.astype(np.float32) / 255.0) ** gamma * 255.0 * gain
    x += rng.normal(0, noise, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def bird_like(crop: np.ndarray, scale: float = 0.5, blur: float = 1.2, contrast: float = 0.5) -> np.ndarray:
    h, w = crop.shape[:2]
    nh, nw = max(4, int(round(h * scale))), max(4, int(round(w * scale)))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), blur)
    mean = small.mean(axis=(0, 1), keepdims=True)
    return np.clip(mean + contrast * (small - mean), 0, 255).astype(np.uint8)


def plant(img: np.ndarray, patch: np.ndarray, boxes: np.ndarray, rng, tries: int = 100):
    """Pastes patch where it overlaps no existing box (with a margin of half its size). Returns the new image and the
    planted box, or the image unchanged and None."""
    H, W = img.shape[:2]
    h, w = patch.shape[:2]
    if h >= H or w >= W:
        return img, None
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    for _ in range(tries):
        x, y = int(rng.integers(0, W - w)), int(rng.integers(0, H - h))
        b = np.array([x - w / 2, y - h / 2, x + 1.5 * w, y + 1.5 * h])
        clash = ((np.minimum(b[2], boxes[:, 2]) > np.maximum(b[0], boxes[:, 0])) &
                 (np.minimum(b[3], boxes[:, 3]) > np.maximum(b[1], boxes[:, 1]))).any() if len(boxes) else False
        if not clash:
            out = img.copy()
            out[y:y + h, x:x + w] = patch
            return out, np.array([x, y, x + w, y + h], float)
    return img, None


def make_variant(variant: str, frames: pd.DataFrame, gts: pd.DataFrame, read_bytes, out_dir, rng, donors: list,
                 share: float = 0.3) -> pd.DataFrame:
    """Writes the changed images and YOLO labels of one round to out_dir (images/, labels/) and returns the hidden
    labels (frame_id, x1, y1, x2, y2, planted). donors: drone crops for planting."""
    from pathlib import Path

    import yolo_io
    assert variant in VARIANTS
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    by = {f: g for f, g in gts.groupby("frame_id")}
    chosen = set(frames.frame_id.to_numpy()[rng.random(len(frames)) < share]) if variant == "planted" else set()
    rows = []
    for r in frames.to_dict("records"):
        img = cv2.imdecode(np.frombuffer(read_bytes(r), np.uint8), cv2.IMREAD_COLOR)
        g = by.get(r["frame_id"])
        boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(float) if g is not None else np.zeros((0, 4))
        for b in boxes:
            rows.append([r["frame_id"], *b, False])
        if variant == "fog":
            img = fog(img)
        elif variant == "low_light":
            img = low_light(img, rng)
        elif r["frame_id"] in chosen:
            patch = bird_like(donors[int(rng.integers(0, len(donors)))])
            img, nb = plant(img, patch, boxes, rng)
            if nb is not None:
                rows.append([r["frame_id"], *nb, True])
        ok, buf = cv2.imencode(r["ext"], img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        stem = yolo_io.file_stem(r["frame_id"])
        (out_dir / "images" / f"{stem}{r['ext']}").write_bytes(buf.tobytes())
        h, w = img.shape[:2]
        lines = [f"0 {(b[1] + b[3]) / 2 / w:.6f} {(b[2] + b[4]) / 2 / h:.6f} {(b[3] - b[1]) / w:.6f} {(b[4] - b[2]) / h:.6f}"
                 for b in rows if b[0] == r["frame_id"]]
        (out_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines))
    return pd.DataFrame(rows, columns=["frame_id", "x1", "y1", "x2", "y2", "planted"])


def donors_from(frames: pd.DataFrame, gts: pd.DataFrame, read_bytes, n: int, rng, min_side: float = 16.0) -> list:
    """Drone crops from labelled frames, drones of side min_side or more."""
    side = np.sqrt((gts.x2 - gts.x1) * (gts.y2 - gts.y1))
    pool = gts[side >= min_side].reset_index(drop=True)
    pick = pool.iloc[rng.choice(len(pool), min(n, len(pool)), replace=False)]
    meta = frames.set_index("frame_id")
    out = []
    for b in pick.itertuples():
        r = meta.loc[b.frame_id].to_dict(); r["frame_id"] = b.frame_id
        img = cv2.imdecode(np.frombuffer(read_bytes(r), np.uint8), cv2.IMREAD_COLOR)
        x1, y1, x2, y2 = (int(round(v)) for v in (b.x1, b.y1, b.x2, b.y2))
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if crop.size:
            out.append(crop)
    return out


def planted_mask(ids: list, gts: pd.DataFrame) -> np.ndarray:
    """The planted flag laid out like candidates.frame_arrays lays out the ground truth."""
    pos = {f: i for i, f in enumerate(ids)}
    row = gts.frame_id.map(pos).to_numpy()
    col = gts.groupby("frame_id").cumcount().to_numpy()
    D = max(int(col.max()) + 1 if len(gts) else 0, 1)
    out = np.zeros((len(ids), D), bool)
    out[row, col] = gts["planted"].to_numpy(bool)
    return out


def fate(world: dict, rows: dict, full, mask: np.ndarray, tau_p: float) -> dict:
    """What a method's labels do with the drones selected by mask: labelled, inside an ignore region, trained as
    background, or on a frame it does not train on."""
    import rounds as rd
    N = world["conf"].shape[0]
    full = np.zeros(N, bool) if full is None else full
    out = {"drones": int((world["gt_mask"] & mask).sum()), "labelled": 0, "ignored": 0, "background": 0}
    for i, rs in rows.items():
        g_all = world["gt"][i][world["gt_mask"][i]]
        sel = mask[i][world["gt_mask"][i]]
        pos = np.array([b for c, b in rs if c == rd.CLS_POS]).reshape(-1, 4)
        ign = np.array([b for c, b in rs if c == rd.CLS_IGN]).reshape(-1, 4)
        free = np.ones(len(g_all), bool)
        for b in pos:
            v = np.where(free, rd.iou_one(b, g_all), -1.0) if len(g_all) else np.zeros(0)
            if len(v) and v.max() >= tau_p:
                free[int(v.argmax())] = False
        for k in np.nonzero(sel)[0]:
            if not free[k]:
                out["labelled"] += 1
                continue
            cx, cy = (g_all[k, 0] + g_all[k, 2]) / 2, (g_all[k, 1] + g_all[k, 3]) / 2
            inside = full[i] or any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in ign)
            out["ignored" if inside else "background"] += 1
    out["unused"] = out["drones"] - out["labelled"] - out["ignored"] - out["background"]
    return out


# ----------------------------------------------------------------------------- figure (600 dpi)
COND_NAMES = {"clean": "Clean round", "planted": "Bird-like drones planted", "fog": "Fog", "low_light": "Low light"}


def fig_stress(validity: pd.DataFrame, fates: pd.DataFrame, path):
    """(a) Mean realised error of the three certificates under each condition, with its one-sided 95% bound; (b) share
    of drones trained as background by B2 and by DuoCert (all drones, and the planted drones alone)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = [c for c in COND_NAMES if c in set(validity.condition)]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    style = {"c1": ("C1 positives", "#2E6DA4", "o"), "c2": ("C2 coverage", "#1B7837", "s"), "c3": ("C3 negatives", "#6B6B6B", "^")}
    for j, (c, (name, colour, marker)) in enumerate(style.items()):
        sub = validity[validity.certificate == c].set_index("condition").reindex(conds)
        x = np.arange(len(conds)) + (j - 1) * 0.18
        ax.errorbar(x, sub["mean"], yerr=[np.zeros(len(conds)), sub["upper"] - sub["mean"]], fmt=marker, color=colour, ms=5,
                    capsize=2.5, lw=0.9, label=name)
    ax.axhline(0.1, color="#222222", lw=0.8, ls=(0, (4, 2)))
    ax.text(len(conds) - 0.5, 0.102, "level 0.1", ha="right", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(conds))); ax.set_xticklabels([COND_NAMES[c] for c in conds], fontsize=7.5)
    ax.set_ylabel("Mean realised error", fontsize=8.5); ax.set_ylim(0, max(0.16, float(validity["upper"].max()) * 1.1))
    ax.set_title("(a) Certificates under attack and scene change", fontsize=9, color="#1F3864")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    ax = axes[1]
    groups = [(c, "all") for c in conds] + ([("planted", "planted")] if "planted" in conds else [])
    short = {"clean": "Clean round", "planted": "Bird-like\ndrones planted", "fog": "Fog", "low_light": "Low light"}
    labels = [short[c] + ("\n(planted drones)" if g == "planted" else "\n(all drones)") for c, g in groups]
    for j, (m, colour, name) in enumerate((("b2", "#D98C1F", "B2: naive self-training"), ("duocert", "#2E6DA4", "DuoCert"))):
        vals = []
        for c, g in groups:
            sub = fates[(fates.condition == c) & (fates.method == m) & (fates.drones_kind == g)]
            vals.append(float((sub.background / sub.drones.clip(lower=1)).mean()) if len(sub) else np.nan)
        x = np.arange(len(groups)) + (j - 0.5) * 0.36
        ax.bar(x, vals, width=0.34, color=colour, label=name)
        for xx, v in zip(x, vals):
            ax.text(xx, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(np.arange(len(groups))); ax.set_xticklabels(labels, fontsize=6.6)
    ax.set_ylabel("Share of drones trained as background", fontsize=8.5); ax.set_ylim(0, 1.15)
    ax.set_title("(b) Drones the training labels call background", fontsize=9, color="#1F3864")
    ax.legend(fontsize=7, frameon=False, loc="upper center", ncol=2)
    for a in axes:
        a.grid(axis="y", color="#E3E6EB", lw=0.5)
        for edge in ("top", "right"):
            a.spines[edge].set_visible(False)
        a.tick_params(axis="y", labelsize=7.5)
    axes[0].tick_params(axis="x", labelsize=7.5)
    axes[1].tick_params(axis="x", labelsize=6.8)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)
