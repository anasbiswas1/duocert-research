"""Raw data for each site: fetching, extraction and one reader per annotation format.

Every reader returns a list of Recording objects with per-frame labels in pixel corner coordinates. A recording is a
video, a folder of video frames, or (for image datasets) a single image. Labels for frame i are None when the frame
carries no annotation (it is skipped), an empty list when it is annotated as having no target, or a list of
(class, x1, y1, x2, y2) boxes.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import config

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".m4v", ".wmv"}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".rar", ".7z")
SPLIT_NAMES = {"train": "train", "training": "train", "trainval": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test", "test-dev": "test", "test_dev": "test",
               "testdev": "test", "track1_test": "test", "track2_test": "test"}


@dataclass
class Recording:
    site: str
    recording: str
    official_split: str | None
    source_type: str                   # "video", "frames" or "image"
    paths: list
    labels: list
    fps: float | None = None
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- fetching and extraction
def is_archive(p: Path) -> bool:
    n = p.name.lower()
    return p.is_file() and n.endswith(ARCHIVE_SUFFIXES)


def _archive_ok(p: Path) -> bool:
    import tarfile
    import zipfile
    n = p.name.lower()
    if n.endswith(".zip"):
        return zipfile.is_zipfile(p)
    if n.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2")):
        return tarfile.is_tarfile(p)
    return p.stat().st_size > 0


def _gdown(file_id: str, out_dir: Path) -> tuple[bool, str]:
    try:
        import gdown
    except ImportError:
        return False, "gdown is not installed"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        path = gdown.download(id=file_id, output=str(out_dir) + "/", quiet=True, resume=True, retries=3)
    except Exception as e:                       # quota, permission or network errors are reported, never raised
        return False, f"{type(e).__name__}: {str(e)[:300]}"
    if not path:
        return False, "gdown returned no file"
    p = Path(path)
    if not p.exists() or not _archive_ok(p):
        return False, f"downloaded file {p.name} is not a readable archive"
    return True, p.name


def _git_clone(url: str, dest: Path) -> tuple[bool, str]:
    if (dest / ".git").exists():
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        return True, head
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], capture_output=True, text=True)
    if r.returncode != 0:
        return False, (r.stderr or r.stdout)[-300:]
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return True, head


def fetch(site: str) -> dict:
    """Bring the site's raw data to RAW/<site>/ (archives) or LOCAL/extract/<site>/ (git sources).
    Returns a status row; nothing is raised for unavailable data."""
    src = config.SITES[site]["source"]
    raw = config.RAW / site
    raw.mkdir(parents=True, exist_ok=True)
    row = {"site": site, "name": config.SITES[site]["name"], "available": False, "detail": ""}
    if "gdrive" in src:
        details = []
        ok_all = True
        for part, fid in src["gdrive"].items():
            part_dir = raw / part
            if _manual_content(part_dir):
                details.append(f"{part}: present on Drive")
                continue
            ok, msg = _gdown(fid, part_dir)
            details.append(f"{part}: {'downloaded ' if ok else 'download failed: '}{msg}")
            ok_all &= ok
        row.update(available=ok_all, detail="; ".join(details))
        if not ok_all:
            row["detail"] += f" | missing parts can be placed by hand in {raw}/<part>/"
    elif "git" in src:
        ok, msg = _git_clone(src["git"], config.LOCAL / "extract" / site / Path(src["git"]).stem)
        row.update(available=ok, detail=f"git {'commit ' if ok else 'clone failed: '}{msg}")
    elif src.get("manual"):
        ok = _manual_content(raw)
        row.update(available=ok, detail=(f"files found in {raw}" if ok else f"not yet placed in {raw}"))
        if ok and "annotations_git" in src:
            okg, msg = _git_clone(src["annotations_git"], config.LOCAL / "extract" / site / "_annotations_git")
            row["detail"] += f"; published annotations: {'commit ' if okg else 'clone failed: '}{msg}"
    return row


def _manual_content(raw: Path) -> bool:
    if not raw.exists():
        return False
    for p in _files(raw):
        if (is_archive(p) or p.suffix.lower() in IMG_EXT | VIDEO_EXT | {".xml", ".json", ".txt"}):
            return True
    return False


def _extract_one(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    n = archive.name.lower()
    if n.endswith(".zip"):
        cmd = ["unzip", "-q", "-o", str(archive), "-d", str(dest)]
    elif n.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2")):
        cmd = ["tar", "-xf", str(archive), "-C", str(dest)]
    else:
        if shutil.which("7z") is None:
            subprocess.run(["apt-get", "-qq", "install", "-y", "p7zip-full"], capture_output=True)
        cmd = ["7z", "x", "-y", f"-o{dest}", str(archive)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode not in (0, 1) and cmd[0] == "unzip":   # large zips written by some cloud services need 7-Zip
        if shutil.which("7z") is None:
            subprocess.run(["apt-get", "-qq", "install", "-y", "p7zip-full"], capture_output=True)
        r = subprocess.run(["7z", "x", "-y", f"-o{dest}", str(archive)], capture_output=True, text=True)
    if r.returncode not in (0, 1):               # unzip returns 1 for warnings only
        raise RuntimeError(f"extraction failed for {archive.name}: {(r.stderr or r.stdout)[-400:]}")


def extract(site: str) -> Path:
    """Extract every archive under RAW/<site>/ into LOCAL/extract/<site>/<relative path>/<archive stem>/, then any
    archive found inside (one level). Already extracted archives are skipped within a runtime."""
    raw = config.RAW / site
    out = config.LOCAL / "extract" / site
    out.mkdir(parents=True, exist_ok=True)
    archives = sorted(p for p in _files(raw) if is_archive(p)) if raw.exists() else []
    for a in archives:
        rel = a.relative_to(raw)
        dest = out / rel.parent / _stem(a)
        marker = dest / ".extracted"
        if marker.exists():
            continue
        _extract_one(a, dest)
        for inner in sorted(p for p in _files(dest) if is_archive(p)):
            _extract_one(inner, inner.parent / _stem(inner))
            inner.unlink()
        marker.write_text(a.name)
    return out


def _stem(p: Path) -> str:
    n = p.name
    for s in sorted(ARCHIVE_SUFFIXES, key=len, reverse=True):
        if n.lower().endswith(s):
            return n[: -len(s)]
    return p.stem


def roots(site: str) -> list[Path]:
    """Folders a reader walks: the runtime extraction folder first, then the Drive raw folder (loose files)."""
    return [p for p in (config.LOCAL / "extract" / site, config.RAW / site) if p.exists()]


# ----------------------------------------------------------------------------- helpers
def official_split(path: Path, root: Path) -> str | None:
    parts = path.relative_to(root).parts[:-1]
    found = None
    for part in parts:
        if part.lower() in SPLIT_NAMES:
            found = SPLIT_NAMES[part.lower()]
    return found


def _files(root: Path):
    """All files under root, following symbolic links and Drive shortcuts, in a fixed order."""
    import os
    for d, dirs, files in os.walk(root, followlinks=True):
        dirs.sort()
        for name in sorted(files):
            yield Path(d) / name


def _walk(rs: list[Path], suffixes: set[str] | None = None, names: set[str] | None = None):
    for root in rs:
        for p in _files(root):
            if p.name.startswith("._"):
                continue
            if suffixes is not None and p.suffix.lower() not in suffixes:
                continue
            if names is not None and p.name.lower() not in names:
                continue
            yield root, p


def map_class(name: str) -> str:
    n = str(name).strip().lower()
    for c in config.OTHER_CLASSES:
        if c in n:
            return c
    return config.DRONE


def _natural(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# ----------------------------------------------------------------------------- readers
def read_voc_images(site: str, rs: list[Path]) -> tuple[list[Recording], dict]:
    """Image datasets with one Pascal VOC XML file (or a normalised YOLO text file) per image, matched by file stem
    within the official split."""
    images, anns, stats = {}, {}, {"collisions": 0, "no_annotation": 0, "raw_classes": {}, "label_format": set()}
    for root, p in _walk(rs, IMG_EXT | {".xml", ".txt"}):
        split = official_split(p, root)
        key = (split, p.stem)
        if p.suffix.lower() in IMG_EXT:
            if key in images and images[key] != p:
                stats["collisions"] += 1
                continue
            images[key] = p
        elif p.suffix.lower() == ".xml":
            anns[key] = p                                        # an XML file wins over a text file of the same stem
        elif not p.name.lower().startswith(("readme", "license", "classes")):
            anns.setdefault(key, p)
    recs = []
    for (split, stem) in sorted(images, key=lambda k: (str(k[0]), _natural(k[1]))):
        img = images[(split, stem)]
        a = anns.get((split, stem))
        if a is None:
            stats["no_annotation"] += 1
            continue
        boxes = _parse_voc(a, stats) if a.suffix.lower() == ".xml" else _parse_yolo_txt(a, img, stats)
        recs.append(Recording(site, f"{split or 'all'}/{stem}", split, "image", [str(img)], [boxes]))
    stats["label_format"] = sorted(stats["label_format"])
    return recs, stats


def _parse_voc(path: Path, stats: dict) -> list:
    stats["label_format"].add("voc_xml")
    root = ET.parse(path).getroot()
    out = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "drone").strip()
        stats["raw_classes"][name] = stats["raw_classes"].get(name, 0) + 1
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1, y1, x2, y2 = (float(bb.findtext(k) or 0) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append((map_class(name), x1, y1, x2, y2))
    return out


def _parse_yolo_txt(path: Path, img: Path, stats: dict) -> list:
    from PIL import Image
    stats["label_format"].add("yolo_txt")
    w, h = Image.open(img).size
    out = []
    for line in path.read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if len(t) != 5:
            raise ValueError(f"{path}: expected 5 columns in a YOLO label line, got {line!r}")
        c, cx, cy, bw, bh = int(float(t[0])), *map(float, t[1:])
        if max(cx, cy, bw, bh) > 1.0 + 1e-6:
            raise ValueError(f"{path}: values above 1, not a normalised YOLO line: {line!r}")
        stats["raw_classes"][str(c)] = stats["raw_classes"].get(str(c), 0) + 1
        out.append((config.DRONE, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def read_dvb(site: str, rs: list[Path]) -> tuple[list[Recording], dict]:
    """Drone-vs-Bird: one video per recording and one text file per video, one line per frame:
    frame n_objects [x_left y_top width height class] * n_objects. Annotations shipped with the videos take
    precedence over the published copy in the challenge repository."""
    videos = {}
    for _, p in _walk(rs, VIDEO_EXT):
        videos.setdefault(p.stem, p)
    anns = {}
    for root in rs:
        for p in _files(root):
            if p.suffix.lower() == ".txt" and "_annotations_git" not in p.parts:
                anns.setdefault(p.stem, p)
    git_ann = config.LOCAL / "extract" / site / "_annotations_git"
    for p in (_files(git_ann) if git_ann.exists() else []):
        if p.suffix.lower() == ".txt":
            anns.setdefault(p.stem, p)
    stats = {"videos": len(videos), "videos_without_annotation": [], "raw_classes": {}, "label_format": ["dvb_txt"]}
    recs = []
    for stem in sorted(videos, key=_natural):
        a = anns.get(stem)
        if a is None:
            stats["videos_without_annotation"].append(stem)
            continue
        recs.append(Recording(site, stem, None, "video", [str(videos[stem])], parse_dvb(a, stats)))
    return recs, stats


def parse_dvb(path: Path, stats: dict | None = None) -> list:
    rows = {}
    for line in Path(path).read_text().splitlines():
        t = line.split()
        if len(t) < 2:
            continue
        f, k = int(t[0]), int(t[1])
        boxes = []
        for i in range(k):
            x, y, w, h = map(float, t[2 + 5 * i: 6 + 5 * i])
            cls = t[6 + 5 * i] if len(t) > 6 + 5 * i else "drone"
            if stats is not None:
                stats["raw_classes"][cls] = stats["raw_classes"].get(cls, 0) + 1
            boxes.append((map_class(cls), x, y, x + w, y + h))
        rows[f] = boxes
    n = max(rows) + 1 if rows else 0
    return [rows.get(i) for i in range(n)]


def parse_sot_json(path: Path) -> list:
    """Anti-UAV label files: 'exist' flags and 'gt_rect' boxes as [x, y, width, height] (the convention of both
    official evaluation toolkits). A frame flagged as not existing is annotated as empty; a frame flagged as existing
    without a usable box is unlabelled."""
    d = json.loads(Path(path).read_text())
    exist = d.get("exist") or []
    rects = d.get("gt_rect") or []
    n = len(exist) if exist else len(rects)
    out = []
    for i in range(n):
        e = exist[i] if i < len(exist) else 1
        r = rects[i] if i < len(rects) else []
        if not e:
            out.append([])
        elif isinstance(r, (list, tuple)) and len(r) == 4 and r[2] > 0 and r[3] > 0:
            x, y, w, h = map(float, r)
            out.append([(config.DRONE, x, y, x + w, y + h)])
        else:
            out.append(None)
    return out


def read_antiuav_rgbt(site: str, rs: list[Path]) -> tuple[list[Recording], dict]:
    """Anti-UAV (318 RGB-thermal pairs): the RGB stream of each sequence (RGB.mp4 with RGB_label.json)."""
    recs, seen, stats = [], set(), {"label_format": ["antiuav_json"], "sequences_without_video": []}
    for root, lab in _walk(rs, names={"rgb_label.json", "visible.json", "visible_label.json"}):
        seq = lab.parent
        if seq.name in seen:
            continue
        vids = [p for p in seq.iterdir() if p.suffix.lower() in VIDEO_EXT and p.stem.lower() in ("rgb", "visible")]
        if not vids:
            stats["sequences_without_video"].append(seq.name)
            continue
        seen.add(seq.name)
        recs.append(Recording(site, seq.name, official_split(lab, root), "video", [str(vids[0])], parse_sot_json(lab)))
    recs.sort(key=lambda r: _natural(r.recording))
    return recs, stats


def read_antiuav410(site: str, rs: list[Path]) -> tuple[list[Recording], dict]:
    """Anti-UAV410 (thermal): one folder of JPEG frames per sequence with IR_label.json, recorded at 25 fps."""
    recs, seen, stats = [], set(), {"label_format": ["antiuav_json"], "frame_label_mismatch": 0}
    for root, lab in _walk(rs, names={"ir_label.json"}):
        seq = lab.parent
        if seq.name in seen:
            continue
        seen.add(seq.name)
        frames = sorted((p for p in seq.iterdir() if p.suffix.lower() in IMG_EXT), key=lambda p: _natural(p.name))
        labels = parse_sot_json(lab)
        if len(labels) != len(frames):
            stats["frame_label_mismatch"] += 1
        n = min(len(labels), len(frames))
        recs.append(Recording(site, seq.name, official_split(lab, root), "frames", [str(p) for p in frames[:n]],
                              labels[:n], fps=config.SEQUENCE_FPS))
    recs.sort(key=lambda r: _natural(r.recording))
    return recs, stats


def read_halmstad(site: str, rs: list[Path]) -> tuple[list[Recording], dict]:
    """Halmstad drone dataset: visible (V_*) and thermal (IR_*) videos, one target class per video
    (DRONE, BIRD, AIRPLANE, HELICOPTER), MATLAB groundTruth labels read with mcos-decoder."""
    from mcos_decoder import load_groundtruth
    recs, stats = [], {"label_format": ["matlab_groundtruth"], "videos_without_labels": [], "label_frame_mismatch": 0,
                       "videos_per_class": {}}
    for root, lab in _walk(rs, {".mat"}):
        if not lab.stem.upper().endswith("_LABELS"):
            continue
        stem = lab.stem[: -len("_LABELS")]
        vid = next((lab.with_name(stem + e) for e in (".mp4", ".MP4", ".avi") if lab.with_name(stem + e).exists()), None)
        if vid is None:
            stats["videos_without_labels"].append(stem)
            continue
        parts = stem.split("_")
        modality = {"IR": "thermal", "V": "visible"}.get(parts[0].upper(), parts[0])
        cls = map_class(parts[1]) if len(parts) > 1 else config.DRONE
        stats["videos_per_class"][cls] = stats["videos_per_class"].get(cls, 0) + 1
        boxes = load_groundtruth(str(lab))
        labels = [[] if b is None else [(cls, b[0], b[1], b[0] + b[2], b[1] + b[3])] for b in boxes]
        recs.append(Recording(site, stem, None, "video", [str(vid)], labels,
                              meta={"modality": modality, "video_class": cls}))
    recs.sort(key=lambda r: _natural(r.recording))
    return recs, stats


READERS = {"voc_images": read_voc_images, "dvb": read_dvb, "antiuav_rgbt": read_antiuav_rgbt,
           "antiuav410": read_antiuav410, "halmstad": read_halmstad}


def read(site: str) -> tuple[list[Recording], dict]:
    return READERS[config.SITES[site]["reader"]](site, roots(site))
