"""YOLO detection format: one class, "drone" (class 0). Labels are written from the box table when a training set is
materialised on the runtime disk; non-drone boxes (birds, aircraft) are never written as training labels."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import config


def yolo_lines(boxes: pd.DataFrame, w: int, h: int) -> list[str]:
    out = []
    for b in boxes[boxes.cls == config.DRONE].itertuples():
        cx, cy = (b.x1 + b.x2) / 2 / w, (b.y1 + b.y2) / 2 / h
        bw, bh = (b.x2 - b.x1) / w, (b.y2 - b.y1) / h
        out.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return out


def file_stem(frame_id: str) -> str:
    return frame_id.replace("/", "__")


def materialize(frames: pd.DataFrame, boxes: pd.DataFrame, out_dir: Path, read_bytes) -> list[Path]:
    """Write images/ and labels/ for Ultralytics. Returns the image paths."""
    img_dir, lab_dir = out_dir / "images", out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    by_frame = {k: g for k, g in boxes[boxes.frame_id.isin(frames.frame_id)].groupby("frame_id")}
    paths = []
    for _, r in frames.iterrows():
        stem = file_stem(r.frame_id)
        p = img_dir / f"{stem}{r.ext}"
        p.write_bytes(read_bytes(r))
        g = by_frame.get(r.frame_id, boxes.iloc[0:0])
        (lab_dir / f"{stem}.txt").write_text("\n".join(yolo_lines(g, int(r.width), int(r.height))))
        paths.append(p)
    return paths


def validate_dir(out_dir: Path) -> dict:
    """Every label line has five fields, class 0, and coordinates inside the image."""
    bad, lines, files = [], 0, 0
    for lab in sorted((out_dir / "labels").glob("*.txt")):
        files += 1
        for line in lab.read_text().splitlines():
            if not line.strip():
                continue
            lines += 1
            t = line.split()
            ok = len(t) == 5 and t[0] == "0"
            if ok:
                cx, cy, w, h = map(float, t[1:])
                ok = 0 < w <= 1 and 0 < h <= 1 and 0 <= cx - w / 2 + 1e-6 and cx + w / 2 <= 1 + 1e-6 \
                    and 0 <= cy - h / 2 + 1e-6 and cy + h / 2 <= 1 + 1e-6
            if not ok:
                bad.append(f"{lab.name}: {line}")
    return {"label_files": files, "label_lines": lines, "bad_lines": len(bad), "examples": bad[:5]}


def ultralytics_load(out_dir: Path) -> dict:
    """Ultralytics' own dataset class reads the materialised folder (the same code path as training)."""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    data = {"names": {0: config.DRONE}, "nc": 1, "channels": 3}
    ds = YOLODataset(img_path=str(out_dir / "images"), data=data, task="detect", imgsz=640, augment=False,
                     hyp=get_cfg(), cache=False, rect=False, batch_size=1, stride=32, pad=0.5)
    n_boxes = sum(len(l["cls"]) for l in ds.labels)
    sample = ds[0]
    return {"images": len(ds.labels), "boxes": int(n_boxes), "sample_tensor": list(sample["img"].shape)}
