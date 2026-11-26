"""Frame store: sampled frames of every site in tar shards on Drive, with frame and box tables that record each
frame's shard, byte offset and size, so that any frame can be read back without unpacking a shard.

Video is sampled at config.FPS_TARGET frames per second and stored as JPEG; image files and the JPEG frames of
frame-folder sequences are copied byte for byte. Boxes are clipped to the frame and boxes thinner than
config.MIN_BOX_SIDE are dropped. A site is written shard by shard; each closed shard has its own part tables, so an
interrupted build resumes at the next unfinished recording.
"""
from __future__ import annotations

import io
import json
import shutil
import tarfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config

FRAME_COLS = ["frame_id", "site", "recording", "official_split", "src_index", "ext", "width", "height", "n_drone",
              "n_other", "shard", "member", "offset", "size", "phash", "modality", "video_class", "exif_rotated"]
BOX_COLS = ["frame_id", "cls", "x1", "y1", "x2", "y2"]


def stride_for(fps: float | None) -> int:
    if not fps or fps <= 0:
        return 1
    return max(1, int(round(fps / config.FPS_TARGET)))


def kept_indices(rec) -> list[int]:
    if rec.source_type == "image":
        return [0] if rec.labels and rec.labels[0] is not None else []
    s = stride_for(rec.fps)
    return [i for i in range(0, len(rec.labels), s) if rec.labels[i] is not None]


def _video_fps(path: str) -> float:
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else 25.0


def _decode_video(task):
    """Worker: decode one video and JPEG-encode the kept frames. Returns [(index, bytes, w, h, '', 0)]."""
    import cv2
    cv2.setNumThreads(1)                               # one decoder thread per worker process
    path, keep, quality = task
    keep_set, last, out = set(keep), max(keep), []
    cap = cv2.VideoCapture(path)
    i = 0
    while i <= last:
        if not cap.grab():
            break
        if i in keep_set:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if ok:
                    out.append((i, buf.tobytes(), w, h, "", 0))
        i += 1
    cap.release()
    return out


def _read_images(task):
    """Worker: read image files byte for byte, with size, EXIF orientation flag and (optionally) a perceptual hash."""
    from PIL import Image
    items, want_hash = task
    out = []
    for i, path in items:
        data = Path(path).read_bytes()
        im = Image.open(io.BytesIO(data))
        w, h = im.size
        try:
            rot = int(im.getexif().get(274, 1) not in (1, None))
        except Exception:
            rot = 0
        ph = ""
        if want_hash:
            import imagehash
            if im.format == "JPEG":
                im.draft("L", (256, 256))
            ph = str(imagehash.phash(im.convert("L"), hash_size=8))
        out.append((i, data, w, h, ph, rot))
    return out


def clean_boxes(boxes, w: int, h: int) -> tuple[list, int, int]:
    """Clip to the frame; drop thin boxes. Returns (kept, n_dropped, n_outside) where outside counts boxes that
    extended more than one pixel beyond the frame before clipping."""
    kept, dropped, outside = [], 0, 0
    for cls, x1, y1, x2, y2 in boxes:
        if x1 < -1 or y1 < -1 or x2 > w + 1 or y2 > h + 1:
            outside += 1
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        if cx2 - cx1 < config.MIN_BOX_SIDE or cy2 - cy1 < config.MIN_BOX_SIDE:
            dropped += 1
            continue
        kept.append((cls, cx1, cy1, cx2, cy2))
    return kept, dropped, outside


class ShardWriter:
    """Writes one tar shard on the runtime disk, then copies it to Drive when closed."""

    def __init__(self, site: str, index: int, local_dir: Path, drive_dir: Path):
        self.name = f"shard_{index:05d}.tar"
        self.local = local_dir / self.name
        self.drive = drive_dir / self.name
        local_dir.mkdir(parents=True, exist_ok=True)
        drive_dir.mkdir(parents=True, exist_ok=True)
        self.tar = tarfile.open(self.local, "w", format=tarfile.GNU_FORMAT)
        self.n = 0
        self.bytes = 0

    def add(self, data: bytes, ext: str) -> str:
        member = f"{self.n:08d}{ext}"
        info = tarfile.TarInfo(member)
        info.size = len(data)
        self.tar.addfile(info, io.BytesIO(data))
        self.n += 1
        self.bytes += len(data)
        return member

    def close(self) -> dict:
        self.tar.close()
        offsets = {}
        with tarfile.open(self.local, "r") as t:
            for m in t:
                offsets[m.name] = (m.offset_data, m.size)
        tmp = self.drive.with_suffix(".tar.partial")
        shutil.copyfile(self.local, tmp)
        tmp.replace(self.drive)
        if self.drive.stat().st_size != self.local.stat().st_size:
            raise IOError(f"copy of {self.name} to Drive is incomplete")
        self.local.unlink()
        return offsets


def _part_paths(site: str, k: int):
    d = config.MANIFESTS / site
    return d / f"part_{k:05d}_frames.parquet", d / f"part_{k:05d}_boxes.parquet", d / f"part_{k:05d}_recordings.json"


def _done_parts(site: str) -> list[int]:
    d = config.MANIFESTS / site
    if not d.exists():
        return []
    ks = []
    for p in d.glob("part_*_recordings.json"):
        k = int(p.name.split("_")[1])
        f, b, _ = _part_paths(site, k)
        if f.exists() and b.exists():
            ks.append(k)
    return sorted(ks)


def done_marker(site: str) -> Path:
    return config.MANIFESTS / f"{site}_DONE.json"


def is_built(site: str) -> bool:
    m = done_marker(site)
    return m.exists() and json.loads(m.read_text()).get("store_version") == config.STORE_VERSION


def reset_site(site: str) -> None:
    for p in (config.MANIFESTS / site, config.FRAMES / site):
        shutil.rmtree(p, ignore_errors=True)
    for p in (done_marker(site), config.MANIFESTS / f"{site}_frames.parquet", config.MANIFESTS / f"{site}_boxes.parquet"):
        if p.exists():
            p.unlink()


def build_site(site: str, recordings: list, reader_stats: dict, workers: int | None = None, log=print) -> dict:
    """Write every recording's kept frames into shards and the frame and box tables. Resumes from closed shards."""
    if is_built(site):
        return json.loads(done_marker(site).read_text())
    if not recordings:
        raise ValueError(f"{site}: the reader found no recordings")
    if done_marker(site).exists():                     # built by an older store version
        reset_site(site)
    want_hash = config.SITES[site]["grouping"] == "near_duplicate"
    parts = _done_parts(site)
    done = set()
    for k in parts:
        done |= set(json.loads(_part_paths(site, k)[2].read_text())["recordings"])
    next_k = (max(parts) + 1) if parts else 0
    for p in (config.FRAMES / site).glob("shard_*.tar*") if (config.FRAMES / site).exists() else []:
        k = int(p.name.split("_")[1].split(".")[0])
        if k not in parts:                             # a shard copied without its tables: rewritten below
            p.unlink()
    todo = [r for r in recordings if r.recording not in done]
    log(f"{site}: {len(recordings)} recordings, {len(done)} already stored, {len(todo)} to store")
    stats = {"boxes_dropped": 0, "boxes_outside": 0}            # per part; summed over all parts in finalize
    local_dir = config.LOCAL / "shards" / site
    shutil.rmtree(local_dir, ignore_errors=True)
    writer, rows, boxes, recs_in_shard = None, [], [], []

    def flush():
        nonlocal writer, rows, boxes, recs_in_shard, next_k
        if writer is None:
            if recs_in_shard:                          # recordings without kept frames still count as done
                f, b, r = _part_paths(site, next_k)
                f.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(columns=FRAME_COLS).to_parquet(f, index=False)
                pd.DataFrame(columns=BOX_COLS).to_parquet(b, index=False)
                r.write_text(json.dumps({"recordings": recs_in_shard, **stats}))
                next_k += 1
                recs_in_shard = []
                stats.update(boxes_dropped=0, boxes_outside=0)
            return
        offsets = writer.close()
        fr = pd.DataFrame(rows, columns=FRAME_COLS)
        fr["offset"] = [offsets[m][0] for m in fr.member]
        fr["size"] = [offsets[m][1] for m in fr.member]
        f, b, r = _part_paths(site, next_k)
        f.parent.mkdir(parents=True, exist_ok=True)
        fr.to_parquet(f, index=False)
        pd.DataFrame(boxes, columns=BOX_COLS).to_parquet(b, index=False)
        r.write_text(json.dumps({"recordings": recs_in_shard, **stats}))
        log(f"  {writer.name}: {len(fr)} frames, {writer.bytes / 1e9:.2f} GB, {len(recs_in_shard)} recordings")
        next_k += 1
        writer, rows, boxes, recs_in_shard = None, [], [], []
        stats.update(boxes_dropped=0, boxes_outside=0)

    def tasks():
        for rec in todo:
            keep = kept_indices(rec)
            if rec.source_type == "video":
                if rec.fps is None:
                    rec.fps = _video_fps(rec.paths[0])
                    keep = kept_indices(rec)
                yield rec, keep, (_decode_video, (rec.paths[0], keep, config.JPEG_QUALITY)) if keep else None
            else:
                items = [(i, rec.paths[i] if rec.source_type == "frames" else rec.paths[0]) for i in keep]
                yield rec, keep, (_read_images, (items, want_hash)) if keep else None

    n_workers = workers or config.DECODE_WORKERS
    pool = Pool(n_workers) if n_workers > 1 else None
    try:
        it = tasks()
        while True:
            batch = [x for _, x in zip(range(max(4, 2 * n_workers)), it)]
            if not batch:
                break
            jobs = [b[2] for b in batch if b[2] is not None]
            results = (pool.map(_run_job, jobs) if pool else [_run_job(j) for j in jobs])
            res_iter = iter(results)
            for rec, keep, job in batch:
                frames = next(res_iter) if job is not None else []
                for i, data, w, h, ph, rot in frames:
                    kept, dropped, outside = clean_boxes(rec.labels[i], w, h)
                    stats["boxes_dropped"] += dropped
                    stats["boxes_outside"] += outside
                    if writer is None:
                        writer = ShardWriter(site, next_k, local_dir, config.FRAMES / site)
                    ext = Path(rec.paths[i] if rec.source_type == "frames" else rec.paths[0]).suffix.lower() \
                        if rec.source_type != "video" else ".jpg"
                    ext = ".jpg" if ext == ".jpeg" else ext
                    member = writer.add(data, ext)
                    fid = f"{site}/{rec.recording}/{i:06d}"
                    nd = sum(1 for b in kept if b[0] == config.DRONE)
                    rows.append([fid, site, rec.recording, rec.official_split, i, ext, w, h, nd, len(kept) - nd,
                                 writer.name, member, -1, -1, ph, rec.meta.get("modality", ""),
                                 rec.meta.get("video_class", ""), rot])
                    boxes.extend([fid, *b] for b in kept)
                recs_in_shard.append(rec.recording)
                if writer is not None and writer.bytes >= config.SHARD_BYTES:
                    flush()
        flush()
    finally:
        if pool:
            pool.close()
            pool.join()
    return finalize(site, reader_stats)


def _run_job(job):
    fn, arg = job
    return fn(arg)


def finalize(site: str, reader_stats: dict) -> dict:
    parts = _done_parts(site)
    pj = [json.loads(_part_paths(site, k)[2].read_text()) for k in parts]
    stats = {key: int(sum(p.get(key, 0) for p in pj)) for key in ("boxes_dropped", "boxes_outside")}
    fr = pd.concat([pd.read_parquet(_part_paths(site, k)[0]) for k in parts], ignore_index=True)
    bx = pd.concat([pd.read_parquet(_part_paths(site, k)[1]) for k in parts], ignore_index=True)
    fr = fr.astype({"src_index": int, "width": int, "height": int, "n_drone": int, "n_other": int, "offset": int,
                    "size": int, "exif_rotated": int})
    fr.to_parquet(config.MANIFESTS / f"{site}_frames.parquet", index=False)
    bx.to_parquet(config.MANIFESTS / f"{site}_boxes.parquet", index=False)
    meta = {"site": site, "store_version": config.STORE_VERSION, "frames": int(len(fr)), "boxes": int(len(bx)),
            "recordings": int(fr.recording.nunique()), "shards": int(fr.shard.nunique()),
            "bytes": int(fr["size"].sum()), **stats,
            "reader": {k: (v if not isinstance(v, set) else sorted(v)) for k, v in reader_stats.items()}}
    done_marker(site).write_text(json.dumps(meta, indent=2, default=str))
    return meta


def load(site: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    fr = pd.read_parquet(config.MANIFESTS / f"{site}_frames.parquet")
    bx = pd.read_parquet(config.MANIFESTS / f"{site}_boxes.parquet")
    return fr, bx


def read_bytes(row) -> bytes:
    with open(config.FRAMES / row["site"] / row["shard"], "rb") as f:
        f.seek(int(row["offset"]))
        return f.read(int(row["size"]))


def read_image(row) -> np.ndarray:
    """Frame as a BGR array (OpenCV convention)."""
    import cv2
    buf = np.frombuffer(read_bytes(row), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
