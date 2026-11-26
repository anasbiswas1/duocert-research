"""Central config. Paths, sites, protocol and pre-registered constants live here; notebooks import them and never
hardcode them."""
import os
from pathlib import Path

PROJECT = "DUOCERT"
REPO_NAME = "duocert-research"
GH_USER = "anasbiswas1"

DRIVE_ROOT = Path(os.environ.get("DUOCERT_DRIVE_ROOT", f"/content/drive/MyDrive/{PROJECT}_Research"))
REPO_DIR = Path(os.environ.get("DUOCERT_REPO_ROOT", str(DRIVE_ROOT / REPO_NAME)))
LOCAL = Path(os.environ.get("DUOCERT_LOCAL", "/content/duocert_local"))   # runtime disk: extraction and scratch

NOTEBOOKS = REPO_DIR / "notebooks"
SRC = REPO_DIR / "src"
REPORTS = REPO_DIR / "reports"
FIGURES = REPO_DIR / "figures"
TESTS = REPO_DIR / "tests"
DATA = REPO_DIR / "data"              # gitignored: frame shards, manifests, model caches
EXTERNAL = REPO_DIR / "external"      # gitignored: third-party repositories
RAW = DRIVE_ROOT / "raw"              # downloaded or hand-placed archives, one folder per site, outside the repository
FRAMES = DATA / "frames"              # tar shards of sampled frames, one folder per site
MANIFESTS = DATA / "manifests"        # frame and box tables with shard offsets, one pair per site

STORE_VERSION = "1"   # bumped whenever frame selection, encoding or box cleaning changes; older stores are rebuilt

# ----------------------------------------------------------------------------- frames
FPS_TARGET = 5                 # video is sampled at 5 frames per second (plan v2, Section 5.1)
SEQUENCE_FPS = 25              # frame-folder sequences (Anti-UAV410) were recorded at 25 frames per second
JPEG_QUALITY = 95              # frames decoded from video are stored as JPEG at this quality; image files are copied
SHARD_BYTES = 1_000_000_000    # a shard closes at the first recording boundary after this size
MIN_BOX_SIDE = 1.0             # boxes narrower or shorter than this after clipping to the frame are dropped
DECODE_WORKERS = max(1, (os.cpu_count() or 2))
MODELS = DATA / "models"       # detector weights and text encoders are downloaded here, never into the repository

# ----------------------------------------------------------------------------- sites (plan v2, Section 7.1)
# reader: the parser in src/sites.py; source: how the raw data reaches RAW/<site>/ (gdrive file ids, a git repository,
# or placed by hand); official_test: the published test split is kept as the test partition; multi_box: the
# annotation format can hold more than one drone per frame; joint: sites that share recordings are split together.
SITES = {
    "S1": {"name": "DUT Anti-UAV", "reader": "voc_images", "imagery": "RGB images", "view": "ground to air",
           "source": {"gdrive": {"train": "1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj",
                                 "val": "1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n",
                                 "test": "1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0"}},
           "official_test": False, "multi_box": True, "grouping": "near_duplicate", "joint": None, "role": "federated",
           "birds": "not labelled", "licence": "Apache-2.0 (repository)"},
    # S1 official_test is False: the published train, val and test images share near-duplicate frames of the same
    # videos (consecutive test images match every other train image; 934 near-duplicate groups that hold a test image
    # contain 8,796 of the 10,000 images), so keeping the published test set would leave 1,204 images for training.
    "S2": {"name": "Drone-vs-Bird", "reader": "dvb", "imagery": "RGB video", "view": "ground to air",
           "source": {"manual": True, "annotations_git": "https://github.com/wosdetc/challenge.git"},
           "official_test": False, "multi_box": True, "grouping": "recording", "joint": None, "role": "federated",
           "birds": "present, not labelled", "licence": "data usage agreement, research use"},
    "S3": {"name": "Det-Fly", "reader": "voc_images", "imagery": "RGB images", "view": "air to air",
           "source": {"manual": True}, "official_test": False, "multi_box": True, "grouping": "near_duplicate",
           "joint": None, "role": "federated", "birds": "not labelled", "licence": "MIT (repository)"},
    "S4": {"name": "Anti-UAV (RGB)", "reader": "antiuav_rgbt", "imagery": "RGB video", "view": "ground to air",
           "source": {"gdrive": {"all": "1NPYaop35ocVTYWHOYQQHn8YHsM9jmLGr"}},
           "official_test": True, "multi_box": False, "grouping": "recording", "joint": "antiuav", "role": "federated",
           "birds": "not labelled", "licence": "MIT (repository)"},
    "S5": {"name": "Anti-UAV410", "reader": "antiuav410", "imagery": "thermal video", "view": "ground to air",
           "source": {"gdrive": {"all": "1zsdazmKS3mHaEZWS2BnqbYHPEcIaH5WR"}},
           "official_test": True, "multi_box": False, "grouping": "recording", "joint": "antiuav", "role": "federated",
           "birds": "not labelled", "licence": "to confirm"},
    "X":  {"name": "Halmstad drone dataset", "reader": "halmstad", "imagery": "visible and thermal video",
           "view": "ground to air", "source": {"git": "https://github.com/DroneDetectionThesis/Drone-detection-dataset.git"},
           "official_test": False, "multi_box": False, "grouping": "recording", "joint": None, "role": "unseen",
           "birds": "labelled (bird videos)", "licence": "CC0-1.0"},
}
FEDERATED_SITES = [s for s, c in SITES.items() if c["role"] == "federated"]
DRONE = "drone"
OTHER_CLASSES = ("bird", "airplane", "helicopter")   # kept as boxes for false-alarm analysis, never trained as drones

# ----------------------------------------------------------------------------- splits (plan v2, Section 7.2)
SEED = 20261115
SPLIT_FRACTIONS = {"seed": 0.10, "stream": 0.60, "dev": 0.10, "test": 0.20}
STREAM_ROUNDS = (2, 3, 4, 5)       # round 1 trains on the seed partition
SPLIT_VERSION = {"S1": 2}          # a site's committed split is rewritten once when its version here is raised (default 1)
PHASH_BITS = 64                    # 8 x 8 perceptual hash
PHASH_DUP = 8                      # any two images at Hamming distance <= 8 are near duplicates
PHASH_CHAIN = 12                   # images adjacent in file order at distance <= 12 belong to the same capture run

# ----------------------------------------------------------------------------- annotation completeness (Section 7.1)
COMPLETENESS_FRAMES = 200
SCREEN = {
    "model": "yoloe-11l-seg.pt",                       # open-vocabulary detector (YOLOE), text prompts below
    "prompts": ["drone", "quadcopter", "unmanned aerial vehicle"],
    "conf": 0.10,                                      # detections at or above this confidence are considered
    "imgsz": 1280,
    "iou_labelled": 0.10,                              # a detection overlapping a labelled box this much is that box
    "ioa_labelled": 0.50,                              # ... as is a detection lying mostly inside a (loose) labelled box
    "min_side": 8,                                     # detections smaller than 8 pixels on a side are ignored
    "min_recall": 0.5,                                 # below this recall on labelled drones, no flag proves nothing
    "max_sheet": 48,                                   # flagged detections drawn on the review sheet per site
    "review_frames": 48,                               # frames drawn for review by eye where the screen is too weak
    "review_per_sheet": 4,
    "review_width": 1024,                              # pixels per frame on a review sheet
}

# Results of the review by eye of the 00_review_<site>_<k>.jpg sheets; a reviewed site keeps its committed sheets and its
# certificates are set here instead of by the screen.
COMPLETENESS_REVIEW = {
    "S1": {"certificates": "C1, C2, C3",
           "note": "48 frames reviewed by eye (26 Nov 2026): every visible drone has a box, including frames with two "
                   "and three drones; the smallest drones cannot be judged at the review scale"},
}

# ----------------------------------------------------------------------------- protocol defaults carried from plan v2
PROTOCOL = {
    "rounds": 5, "imgsz": 1280, "detector": "yolo11n.pt", "ultralytics": "8.4.213",
    "tau_p": 0.3, "tau_c": 0.3, "tau_n": 0.1, "Q": 3, "c_min": 0.05, "c_low": 0.001, "G_max": 5,
    "alpha": 0.1, "beta": 0.1, "gamma": 0.1, "levels_swept": [0.05, 0.1, 0.2],
    "n_audit": 100, "triage_share": 0.10, "n_check": 200, "costs": {"c_f": 1.0, "c_v": 0.15, "c_d": 0.5},
    "fedavg": {"K": 5, "E": 2}, "seeds": {"headline": 10, "other": 5},
}


def ensure_dirs():
    for p in (NOTEBOOKS, SRC, REPORTS, FIGURES, TESTS, DATA, EXTERNAL, RAW, FRAMES, MANIFESTS, MODELS, LOCAL):
        p.mkdir(parents=True, exist_ok=True)


def preregistration() -> dict:
    return {
        "plan": "DuoCert: Certified Positive Labels and Certified Background for Federated Counter-UAV Detection, "
                "research and implementation plan v2 (15 Nov 2026)",
        "seed": SEED, "fps_target": FPS_TARGET, "sequence_fps": SEQUENCE_FPS, "jpeg_quality": JPEG_QUALITY,
        "min_box_side": MIN_BOX_SIDE, "store_version": STORE_VERSION,
        "sites": {s: {k: c[k] for k in ("name", "imagery", "view", "official_test", "multi_box", "grouping", "joint",
                                        "role", "birds")} for s, c in SITES.items()},
        "split_fractions": SPLIT_FRACTIONS, "stream_rounds": list(STREAM_ROUNDS), "split_version": SPLIT_VERSION,
        "phash": {"bits": PHASH_BITS, "dup": PHASH_DUP, "chain": PHASH_CHAIN},
        "completeness": {"frames": COMPLETENESS_FRAMES, "screen": SCREEN, "review": COMPLETENESS_REVIEW},
        "protocol": PROTOCOL,
    }
