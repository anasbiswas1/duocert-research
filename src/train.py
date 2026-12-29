"""Training for DuoCert (plan v2, Sections 6.8 and 6.9).

Training targets keep three kinds of boxes in one YOLO label file: class 0 positives, class 1 ignore regions and class
2 certified negatives. The detection head has one class; classes 1 and 2 never reach target assignment and only build
the mask of the ignore-aware loss (23) to (25). TargetDataset carries all three through Ultralytics augmentation and
keeps an ignore or negative region whenever any of it is left in the image (the stock filter drops a box that keeps
less than a tenth of its area, which would turn the rest of an ignore region into background). FedAvg (26) averages
all floating-point weights and the BatchNorm running statistics. A local step is one Ultralytics training run started
from the global weights with a fresh optimiser and EMA; the site sends back its EMA weights."""
from __future__ import annotations

import copy
import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ultralytics.data.augment import Compose, RandomPerspective
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK, colorstr
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import unwrap_model

CLS_POS, CLS_IGN, CLS_NEG = 0, 1, 2
TARGET_NAMES = {CLS_POS: "drone", CLS_IGN: "ignore", CLS_NEG: "negative"}
MODEL_NAMES = {CLS_POS: "drone"}
MIN_REGION_SIDE = 1.0      # pixels: an ignore or negative region thinner than this after augmentation is dropped


# ----------------------------------------------------------------------------- the ignore-aware loss (23) to (25)
def region_masks(anchor_xy, batch_idx, cls, bboxes, batch_size, image_wh):
    """Anchor centres inside ignore regions and inside certified negatives, as two (batch, anchors) masks.
    anchor_xy (A, 2) in pixels; bboxes (N, 4) normalised xywh; image_wh = (width, height) of the batch images."""
    n_anchor = anchor_xy.shape[0]
    device = anchor_xy.device
    scale = torch.tensor([image_wh[0], image_wh[1], image_wh[0], image_wh[1]], device=device, dtype=torch.float32)
    x, y = anchor_xy[:, 0], anchor_xy[:, 1]
    out = []
    for c in (CLS_IGN, CLS_NEG):
        sel = cls == c
        mask = torch.zeros(batch_size, n_anchor, dtype=torch.bool, device=device)
        if bool(sel.any()):
            box = xywh2xyxy(bboxes[sel].to(device, torch.float32) * scale)
            inside = (x[None] >= box[:, :1]) & (x[None] <= box[:, 2:3]) & (y[None] >= box[:, 1:2]) & (y[None] <= box[:, 3:4])
            hits = torch.zeros(batch_size, n_anchor, device=device).index_add_(0, batch_idx[sel].long().to(device),
                                                                              inside.float())
            mask = hits > 0
        out.append(mask)
    return out[0], out[1]


class IgnoreLoss(v8DetectionLoss):
    """Equations (23) to (25). Target assignment, the box and DFL terms and the normaliser Z_cls are those of the stock
    loss computed on the positives alone. The classification term of a prediction is removed when the prediction is not
    assigned to a positive and its centre lies inside an ignore region but not inside a certified negative. With no
    class-1 or class-2 boxes in the batch the stock loss is returned unchanged."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        self._region = None        # (batch, anchors) ignore mask of the current call, None when the batch has no regions
        self._fg = None            # foreground mask of the current call, from the assigner
        assigner, bce = self.assigner, self.bce

        def assign(*args, **kwargs):           # the stock assigner; keeps the foreground mask for the mask below
            out = assigner(*args, **kwargs)
            self._fg = out[3]
            return out

        def masked_bce(pred, target):          # the stock BCE; masked entries are set to exactly zero (no gradient)
            loss = bce(pred, target)
            if self._region is not None:
                iota = self._region & ~self._fg.bool()
                loss = torch.where(iota.unsqueeze(-1), torch.zeros_like(loss), loss)
            return loss

        self.assigner, self.bce = assign, masked_bce

    def loss(self, preds, batch):
        cls = batch["cls"].view(-1)
        regions = cls != CLS_POS
        if not bool(regions.any()):
            self._region = None
            return super().loss(preds, batch)
        keep = ~regions
        positives = {**batch, "cls": batch["cls"][keep], "bboxes": batch["bboxes"][keep],
                     "batch_idx": batch["batch_idx"][keep]}
        feats = preds["feats"]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)
        height, width = feats[0].shape[2] * self.stride[0], feats[0].shape[3] * self.stride[0]
        ign, neg = region_masks(anchor_points * stride_tensor, batch["batch_idx"].view(-1), cls, batch["bboxes"],
                                preds["boxes"].shape[0], (float(width), float(height)))
        self._region = ign & ~neg
        try:
            return super().loss(preds, positives)
        finally:
            self._region, self._fg = None, None


class DuoCertModel(DetectionModel):
    """A one-class YOLO detection model whose training loss is IgnoreLoss."""

    def init_criterion(self):
        if getattr(self.model[-1], "one2one_cv2", None) is not None:
            raise NotImplementedError("end-to-end heads need the ignore mask in their one-to-one branch as well")
        return IgnoreLoss(self)


# ----------------------------------------------------------------------------- targets through augmentation
def keep_regions(rp: RandomPerspective) -> RandomPerspective:
    """After the affine step, Ultralytics keeps a box only if it keeps a tenth of its area; ignore regions and
    certified negatives are kept whenever any of them (at least MIN_REGION_SIDE pixels on each side) is left."""
    if getattr(rp, "_duocert_regions", False):
        return rp
    base_candidates = type(rp).box_candidates
    base_apply = rp.apply_instances
    state = {"cls": None}

    def box_candidates(box1, box2, wh_thr=2, ar_thr=100, area_thr=0.1, eps=1e-16):
        keep = base_candidates(box1, box2, wh_thr=wh_thr, ar_thr=ar_thr, area_thr=area_thr, eps=eps)
        cls = state["cls"]
        if cls is None or cls.size != keep.size:
            return keep
        w2, h2 = box2[2] - box2[0], box2[3] - box2[1]
        return keep | ((cls != CLS_POS) & (w2 >= MIN_REGION_SIDE) & (h2 >= MIN_REGION_SIDE))

    def apply_instances(labels, params=None):
        state["cls"] = np.asarray(labels["cls"]).reshape(-1)
        try:
            return base_apply(labels, params)
        finally:
            state["cls"] = None

    rp.box_candidates = box_candidates
    rp.apply_instances = apply_instances
    rp._duocert_regions = True
    return rp


def _walk(obj, seen=None):
    """Every transform reachable from a Compose, including the pre-transforms of mix-style transforms."""
    seen = set() if seen is None else seen
    if obj is None or id(obj) in seen:
        return
    seen.add(id(obj))
    yield obj
    for child in getattr(obj, "transforms", []) if isinstance(obj, Compose) else []:
        yield from _walk(child, seen)
    yield from _walk(getattr(obj, "pre_transform", None), seen)


class TargetDataset(YOLODataset):
    """YOLO dataset whose label files may hold class 0 (positive), 1 (ignore) and 2 (certified negative) boxes."""

    def __init__(self, *args, data: dict, **kwargs):
        super().__init__(*args, data={**data, "names": dict(TARGET_NAMES), "nc": len(TARGET_NAMES)}, **kwargs)

    def build_transforms(self, hyp):
        transforms = super().build_transforms(hyp)
        for t in _walk(transforms):
            if isinstance(t, RandomPerspective):
                keep_regions(t)
        return transforms


class DuoCertTrainer(DetectionTrainer):
    """Ultralytics detection trainer with TargetDataset, DuoCertModel and no final re-validation of best.pt (the
    weights that leave a local step are its EMA weights after the last epoch)."""

    def build_dataset(self, img_path, mode="train", batch=None):
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return TargetDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=mode == "train",
                             hyp=self.args, rect=bool(self.args.rect) or mode == "val", cache=self.args.cache or None,
                             single_cls=False, stride=gs, pad=0.0 if mode == "train" else 0.5,
                             prefix=colorstr(f"{mode}: "), task=self.args.task, classes=self.args.classes,
                             data=self.data, fraction=1.0, tile=self.args.tile)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            DuoCertModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)
        return model

    def get_class_counts(self):
        cls = np.concatenate([lb["cls"].reshape(-1) for lb in self.train_loader.dataset.labels])
        return np.bincount(cls[cls == CLS_POS].astype(int), minlength=self.data["nc"]).astype(np.float32)

    def final_eval(self):
        return None


# ----------------------------------------------------------------------------- weights and FedAvg (26)
def build_model(cfg: str) -> DetectionModel:
    """A plain one-class DetectionModel built from a model YAML, with fresh weights."""
    model = DetectionModel(cfg, nc=1, verbose=False)
    model.names = dict(MODEL_NAMES)
    return model.float().eval()


def with_state(template: nn.Module, state_dict: dict) -> nn.Module:
    """A copy of the template model carrying the given weights. The template fixes the layer shapes: after loading
    COCO weights, Ultralytics keeps the COCO model's width in the classification branch, which a model built from the
    YAML alone does not have."""
    model = copy.deepcopy(template).float().cpu()
    model.load_state_dict(state_dict, strict=True)
    if hasattr(model, "criterion"):
        model.criterion = None
    return model.eval()


def load_model(path: Path) -> nn.Module:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    return (ckpt.get("ema") or ckpt["model"]).float().eval()


def initial_model(cfg: str, pretrained: str | Path, seed: int) -> DetectionModel:
    """The common starting point of every site: COCO-pretrained weights, with the one-class head rows drawn from a
    fixed seed. As in any Ultralytics fine-tuning from a COCO checkpoint, the classification branch takes the COCO
    model's width and hidden layers; only its last layer is new."""
    from ultralytics.nn.tasks import load_checkpoint
    torch.manual_seed(seed)
    model = DetectionModel(cfg, nc=1, verbose=False)
    model.names = dict(MODEL_NAMES)
    coco, _ = load_checkpoint(str(pretrained))
    model.load(coco, verbose=False)
    return model.float().eval()


def state_hash(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def save_checkpoint(model: nn.Module, path: Path, meta: dict) -> str:
    """Saves an Ultralytics-style checkpoint in FP32 (averaging rounds in FP16 would add rounding at every step).
    Written to a temporary name and renamed, so a broken session never leaves a half-written file."""
    import ultralytics
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = copy.deepcopy(model).float().cpu().eval()
    if hasattr(model, "criterion"):
        model.criterion = None
    digest = state_hash(model.state_dict())
    ckpt = {"model": model, "train_args": {"task": "detect", "imgsz": meta.get("imgsz")}, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "version": ultralytics.__version__, "duocert": {**meta, "state_hash": digest}}
    tmp = path.with_name(path.name + ".partial")
    torch.save(ckpt, tmp)
    tmp.replace(path)
    return digest


def load_state(path: Path) -> tuple[dict, dict]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}, ckpt.get("duocert", {})


def fedavg(states: list[dict], weights) -> dict:
    """Equation (26): weighted average of all floating-point tensors, BatchNorm running means and variances included;
    batch counters are reset to zero. Weights are the training frames of each site."""
    w = np.asarray(weights, dtype=float)
    if len(states) != len(w) or not len(states) or (w <= 0).any():
        raise ValueError("one positive weight per state is needed")
    w = w / w.sum()
    keys = list(states[0])
    if any(list(s) != keys for s in states):
        raise ValueError("states hold different tensors")
    out = {}
    for k in keys:
        v0 = states[0][k]
        if torch.is_floating_point(v0):
            acc = torch.zeros_like(v0, dtype=torch.float64)
            for wi, s in zip(w, states):
                acc += float(wi) * s[k].detach().to(torch.float64)
            out[k] = acc.to(v0.dtype)
        elif k.endswith("num_batches_tracked"):
            out[k] = torch.zeros_like(v0)
        else:
            if any(not torch.equal(s[k], v0) for s in states):
                raise ValueError(f"integer tensor {k} differs between sites")
            out[k] = v0.clone()
    return out


# ----------------------------------------------------------------------------- one federated round
def linear_lr(t: float, lr0: float, lrf: float, total: float) -> float:
    """Ultralytics' linear schedule over a whole round of `total` epochs, at epoch t."""
    return lr0 * (max(1.0 - t / total, 0.0) * (1.0 - lrf) + lrf)


def step_schedule(k: int, K: int, E: int, lr0: float, lrf: float) -> tuple[float, float]:
    """lr0 and lrf for local step k such that the Ultralytics linear schedule of a run of E epochs follows one
    linear schedule over the K * E epochs of the round. Exact for E = 1 and E = 2 (Ultralytics' schedule is linear in
    the epoch index, and two points fix a line); for E > 2 the end points match and the middle stays linear."""
    total = K * E
    start = linear_lr(k * E, lr0, lrf, total)
    if E == 1:
        return start, 1.0
    second = linear_lr(k * E + 1, lr0, lrf, total)
    ratio = second / start                                # Ultralytics: lr(epoch 1) = lr0_k ((1 - 1/E)(1 - lrf_k) + lrf_k)
    lrf_k = (ratio - (1.0 - 1.0 / E)) / (1.0 / E)
    return start, float(lrf_k)


def step_overrides(k: int, K: int, E: int, base: dict) -> dict:
    """Ultralytics settings of local step k. Warmup only in the first step of round 1; mosaic closed in the last step
    (the last E epochs of the round), as Ultralytics closes it for the last epochs of a single run."""
    lr0_k, lrf_k = step_schedule(k, K, E, base["lr0"], base["lrf"])
    return {**base, "epochs": E, "lr0": lr0_k, "lrf": lrf_k,
            "warmup_epochs": base.get("warmup_epochs_first", 1.0) if k == 0 else 0.0,
            "close_mosaic": E if k == K - 1 else 0}


def local_step(model_path: Path, data_yaml: Path, run_dir: Path, overrides: dict) -> tuple[dict, dict]:
    """One local step at one site: Ultralytics training from the global weights; returns the EMA weights (FP32, CPU)
    and a short record of the run."""
    run_dir = Path(run_dir)
    clean = {k: v for k, v in overrides.items() if k != "warmup_epochs_first"}
    args = {"model": str(model_path), "data": str(data_yaml), "project": str(run_dir.parent), "name": run_dir.name,
            "exist_ok": True, "task": "detect", "plots": False, "val": False, **clean}
    t0 = time.time()
    trainer = DuoCertTrainer(overrides=args)
    trainer.train()
    ema = copy.deepcopy(trainer.ema.ema).float().cpu()
    state = {k: v.detach().clone() for k, v in ema.state_dict().items()}
    tl = trainer.tloss if trainer.tloss is not None else {}
    if not isinstance(tl, dict):                           # older Ultralytics: a tensor in loss_names order
        tl = dict(zip(trainer.loss_names or [], tl.detach().reshape(-1)))
    names, tloss = list(tl), [float(v) for v in tl.values()]
    metrics = {k: float(v) for k, v in (trainer.metrics or {}).items() if isinstance(v, (int, float, np.floating))}
    record = {"seconds": round(time.time() - t0, 1), "train_images": len(trainer.train_loader.dataset),
              "batches_per_epoch": len(trainer.train_loader), "criterion": type(unwrap_model(trainer.model).criterion).__name__,
              **{f"train_{n}": round(float(v), 5) for n, v in zip(names, tloss)},
              **{f"val_{k.split('/')[-1]}": round(v, 5) for k, v in metrics.items()}}
    del trainer, ema
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, record


# ----------------------------------------------------------------------------- data on the runtime disk
def export_partition(frames, boxes, out_dir: Path, read_bytes, workers: int = 8) -> dict:
    """Images (bytes as stored) and YOLO labels (drones as class 0) of one partition, on the runtime disk. Frames are
    read in shard order. A folder whose DONE file names the same frames is kept, so a rerun in the same session skips
    the copy."""
    import json
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    import yolo_io
    out_dir = Path(out_dir)
    done = out_dir / "DONE.json"
    ids = sorted(frames.frame_id)
    key = hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]
    if done.exists() and json.loads(done.read_text()).get("key") == key:
        return json.loads(done.read_text())
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir(parents=True)
    wanted = set(ids)
    by_frame = {k: g for k, g in boxes[boxes.frame_id.isin(wanted)].groupby("frame_id")}
    empty = boxes.iloc[0:0]
    rows = frames.sort_values(["shard", "offset"]).to_dict("records")

    def one(r):
        stem = yolo_io.file_stem(r["frame_id"])
        (out_dir / "images" / f"{stem}{r['ext']}").write_bytes(read_bytes(r))
        lines = yolo_io.yolo_lines(by_frame.get(r["frame_id"], empty), int(r["width"]), int(r["height"]))
        (out_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines))
        return len(lines)

    with ThreadPoolExecutor(max(1, workers)) as ex:
        n_boxes = sum(ex.map(one, rows))
    check = yolo_io.validate_dir(out_dir)
    info = {"key": key, "frames": len(rows), "drone_boxes": int(n_boxes),
            **{k: v for k, v in check.items() if k != "examples"}}
    done.write_text(json.dumps(info))
    return info


def image_path(out_dir: Path, frame_id: str, ext: str) -> Path:
    import yolo_io
    return Path(out_dir) / "images" / f"{yolo_io.file_stem(frame_id)}{ext}"


def write_data_yaml(path: Path, train: Path, val: Path) -> Path:
    """Ultralytics data file: one class, three channels. train and val are image folders or image-list files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"train: {train}\nval: {val}\nnames:\n  0: {MODEL_NAMES[0]}\nchannels: 3\n")
    return path


def quick_val(model_path: Path, data_yaml: Path, imgsz: int, batch: int, project: Path, name: str, device=None) -> dict:
    """Ultralytics validation of a checkpoint on the data file's val images (confidence floor 0.001, NMS IoU 0.7)."""
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    r = model.val(data=str(data_yaml), split="val", imgsz=imgsz, batch=batch, conf=0.001, iou=0.7, plots=False,
                  verbose=False, project=str(project), name=name, exist_ok=True, device=device, save_json=False)
    out = {"ap50": float(r.box.map50), "ap50_95": float(r.box.map), "precision": float(r.box.mp),
           "recall": float(r.box.mr)}
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def augmentation_samples(image_paths: list, label_dir: Path, out_dir: Path, imgsz: int, n_samples: int, seed: int):
    """Training samples of real frames after the training augmentation. Each label file keeps its drone boxes; every
    second frame also gets a full-frame ignore box (as a triage-zone or uncertified frame does) and every frame gets one
    certified-negative box away from its drones. Returns (image RGB, classes, xyxy pixels) per sample."""
    import os
    import random
    import shutil

    from ultralytics.cfg import get_cfg
    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "images").mkdir(parents=True)
    (out_dir / "labels").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i, p in enumerate(image_paths):
        p = Path(p)
        os.symlink(p.resolve(), out_dir / "images" / p.name)
        lines = [ln for ln in (Path(label_dir) / f"{p.stem}.txt").read_text().splitlines() if ln.strip()]
        drones = np.array([[float(v) for v in ln.split()[1:]] for ln in lines]).reshape(-1, 4)
        if i % 2 == 0:
            lines.append(f"{CLS_IGN} 0.5 0.5 1.0 1.0")
        for _ in range(50):                                 # a negative box that does not touch any drone
            cx, cy = rng.uniform(0.1, 0.9, 2)
            far = np.all((np.abs(drones[:, 0] - cx) > (drones[:, 2] + 0.08) / 2) |
                         (np.abs(drones[:, 1] - cy) > (drones[:, 3] + 0.08) / 2)) if len(drones) else True
            if far:
                lines.append(f"{CLS_NEG} {cx:.6f} {cy:.6f} 0.08 0.08")
                break
        (out_dir / "labels" / f"{p.stem}.txt").write_text("\n".join(lines))
    random.seed(seed)
    np.random.seed(seed)
    ds = TargetDataset(img_path=str(out_dir / "images"), imgsz=imgsz, augment=True, hyp=get_cfg(), rect=False,
                       batch_size=8, stride=32, pad=0.0, data={"names": dict(MODEL_NAMES), "channels": 3})
    samples = []
    for i in range(n_samples):
        s = ds[i % len(ds)]
        img = s["img"].numpy().transpose(1, 2, 0)
        h, w = img.shape[:2]
        b = s["bboxes"].numpy().reshape(-1, 4) * np.array([w, h, w, h])
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        samples.append((np.ascontiguousarray(img), s["cls"].numpy().reshape(-1).astype(int), xyxy))
    return samples


def quiet_ultralytics(weights_dir: Path, runs_dir: Path) -> None:
    """No experiment trackers or analytics; weights and runs in the given folders."""
    from ultralytics import settings
    want = {"sync": False, "clearml": False, "comet": False, "dvc": False, "mlflow": False, "neptune": False,
            "raytune": False, "tensorboard": False, "wandb": False, "hub": False,
            "weights_dir": str(weights_dir), "runs_dir": str(runs_dir)}
    settings.update({k: v for k, v in want.items() if k in settings})
