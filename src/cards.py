"""Dataset cards: what each site contributes, per partition and round, and the drone size figure."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config

INK, MUTED, GRID, SERIES = "#1f1f1e", "#6b6a64", "#e4e3de", "#2a78d6"


def drone_sides(boxes: pd.DataFrame) -> np.ndarray:
    b = boxes[boxes.cls == config.DRONE]
    return np.sqrt((b.x2 - b.x1).to_numpy() * (b.y2 - b.y1).to_numpy())


def card(site: str, frames: pd.DataFrame, boxes: pd.DataFrame, meta: dict) -> dict:
    cfg = config.SITES[site]
    sides = drone_sides(boxes)
    per_frame = frames.n_drone
    sizes = frames.groupby(["width", "height"]).size().sort_values(ascending=False)
    rd = meta.get("reader", {})
    row = {
        "site": site, "name": cfg["name"], "imagery": cfg["imagery"], "view": cfg["view"], "role": cfg["role"],
        "recordings": int(frames.recording.nunique()), "groups": int(frames.group.nunique()),
        "frames": int(len(frames)), "frames_with_drone": int((per_frame > 0).sum()),
        "empty_frames": int((per_frame == 0).sum()), "drone_boxes": int((boxes.cls == config.DRONE).sum()),
        "other_boxes": int((boxes.cls != config.DRONE).sum()),
        "other_classes": ", ".join(f"{k} {v}" for k, v in boxes[boxes.cls != config.DRONE].cls.value_counts().items()),
        "drones_per_frame_mean": round(float(per_frame.mean()), 3) if len(frames) else 0.0,
        "drones_per_frame_max": int(per_frame.max()) if len(frames) else 0,
        "frame_sizes": "; ".join(f"{w}x{h} ({n})" for (w, h), n in sizes.head(3).items()),
        "drone_side_median_px": round(float(np.median(sides)), 1) if len(sides) else float("nan"),
        "share_tiny_lt16": round(float((sides < 16).mean()), 3) if len(sides) else float("nan"),
        "share_small_16_32": round(float(((sides >= 16) & (sides < 32)).mean()), 3) if len(sides) else float("nan"),
        "share_medium_ge32": round(float((sides >= 32).mean()), 3) if len(sides) else float("nan"),
        "birds": cfg["birds"], "multi_box_format": cfg["multi_box"],
        "official_test_kept": bool(frames.official_test_kept.any()) if "official_test_kept" in frames else False,
        "label_format": ", ".join(rd.get("label_format", [])),
        "boxes_dropped_thin": int(meta.get("boxes_dropped", 0)), "boxes_outside_frame": int(meta.get("boxes_outside", 0)),
        "images_without_annotation": int(rd.get("no_annotation", 0)),
        "exif_rotated_images": int(frames.exif_rotated.sum()),
        "recordings_without_any_box": (int(((frames.n_drone + frames.n_other).groupby(frames.recording).sum() == 0).sum())
                                       if cfg["reader"] != "voc_images" else None),
        "largest_group_share": round(float(frames.groupby("group").size().max() / len(frames)), 4) if len(frames) else 0.0,
        "licence": cfg["licence"],
    }
    for p in ("seed", "stream", "dev", "test", "excluded"):
        row[f"frames_{p}"] = int((frames.partition == p).sum())
    return row


def partition_table(frames: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    nb = boxes[boxes.cls == config.DRONE].groupby("frame_id").size()
    f = frames.assign(drones=frames.frame_id.map(nb).fillna(0).astype(int))
    t = f.groupby(["site", "partition", "round"]).agg(recordings=("recording", "nunique"), groups=("group", "nunique"),
                                                    frames=("frame_id", "size"), drones=("drones", "sum")).reset_index()
    tot = f.groupby("site").frame_id.size()
    t["share_of_site_frames"] = (t.frames / t.site.map(tot)).round(4)
    return t


def size_figure(boxes_by_site: dict, path: Path) -> None:
    """Small multiples, one panel per site: distribution of drone size (square root of box area, log scale). Dashed
    lines at 16 and 32 pixels separate tiny, small, and medium and large drones."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    sites = [s for s in config.SITES if s in boxes_by_site]
    n = len(sites)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.5 * rows), sharex=True, squeeze=False)
    bins = np.logspace(np.log10(2), np.log10(1000), 45)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, site in zip(axes.flat, sites):
        sides = drone_sides(boxes_by_site[site])
        w = np.full(len(sides), 1 / max(1, len(sides)))
        ax.hist(sides, bins=bins, weights=w, color=SERIES, edgecolor="white", linewidth=0.4)
        for x in (16, 32):
            ax.axvline(x, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
            ax.text(x * 1.06, 0.97, f"{x} px", transform=ax.get_xaxis_transform(), fontsize=6, color=MUTED,
                    ha="left", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500, 1000])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"{config.SITES[site]['name']}  (n = {len(sides):,})", fontsize=8.5, color=INK, loc="left")
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of drone boxes", fontsize=7.5, color=INK)
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            below_hidden = r == rows - 1 or not axes[r + 1, c].get_visible()
            if ax.get_visible() and below_hidden:            # the lowest visible panel of each column carries the x axis
                ax.xaxis.set_tick_params(labelbottom=True)
                ax.set_xlabel("Drone size, square root of box area (pixels)", fontsize=7.5, color=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600)
    plt.close(fig)
