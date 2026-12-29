"""CPU tests of the training code (plan v2, Section 9.5): the ignore-aware loss equals the stock Ultralytics loss when
no class-1 or class-2 boxes exist; per-prediction classification terms are exactly zero for masked predictions; ignore
and negative boxes stay aligned with the image through mosaic, flip and affine changes, and a full-frame ignore box
survives mosaic as a quadrant; FedAvg, the step schedule, a short training run and the AP code.
Run: python -m pytest -q tests/test_train.py"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate as ev  # noqa: E402
import train as tr  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data.dataset import YOLODataset  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402
from ultralytics.utils.metrics import compute_ap as ul_compute_ap  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402

CFG = "yolo11n.yaml"
PAD = 114


# ----------------------------------------------------------------------------- loss
def _model(seed=0):
    torch.manual_seed(seed)
    m = tr.DuoCertModel(CFG, nc=1, verbose=False)
    m.args = get_cfg()
    return m.train()


def _batch(rows):
    """rows: (image index, class, cx, cy, w, h) in normalised coordinates."""
    t = torch.tensor(rows, dtype=torch.float32)
    return {"batch_idx": t[:, 0], "cls": t[:, 1:2], "bboxes": t[:, 2:6]}


def _positives(batch):
    keep = batch["cls"].view(-1) == 0
    return {k: v[keep] for k, v in batch.items()}


def _forward(model, img):
    preds = model(img)
    preds["scores"].retain_grad()
    return preds


def test_loss_equals_stock_without_regions():
    model = _model()
    img = torch.rand(2, 3, 160, 160)
    batch = _batch([(0, 0, 0.3, 0.4, 0.2, 0.25), (0, 0, 0.7, 0.6, 0.1, 0.1), (1, 0, 0.5, 0.5, 0.3, 0.2)])
    with torch.no_grad():
        preds = model(img)
    total_a, items_a = tr.IgnoreLoss(model)(preds, batch)
    total_b, items_b = v8DetectionLoss(model)(preds, batch)
    assert torch.equal(total_a, total_b)
    assert all(torch.equal(items_a[k], items_b[k]) for k in items_b)
    empty = _batch([(0, 0, 0.5, 0.5, 0.1, 0.1)])
    empty = {k: v[:0] for k, v in empty.items()}                       # an image batch with no boxes at all
    assert torch.equal(tr.IgnoreLoss(model)(preds, empty)[0], v8DetectionLoss(model)(preds, empty)[0])


def _direct_region(anchors, rows, n_img, w, h):
    """Equation (23) without the assignment term, one anchor and one box at a time."""
    out = np.zeros((n_img, len(anchors)), bool)
    for b in range(n_img):
        for a, (x, y) in enumerate(anchors):
            def inside(c):
                return any(r[0] == b and r[1] == c and (r[2] - r[4] / 2) * w <= x <= (r[2] + r[4] / 2) * w
                           and (r[3] - r[5] / 2) * h <= y <= (r[3] + r[5] / 2) * h for r in rows)
            out[b, a] = inside(1) and not inside(2)
    return out


def test_masked_classification_terms_are_exactly_zero():
    model = _model(1)
    img = torch.rand(2, 3, 160, 160)
    rows = [(0, 0, 0.30, 0.30, 0.20, 0.20),      # a positive inside the ignore region of image 0
            (0, 1, 0.35, 0.40, 0.60, 0.60),      # ignore region
            (0, 2, 0.45, 0.50, 0.15, 0.15),      # certified negative inside it: not masked
            (1, 1, 0.50, 0.50, 1.00, 1.00),      # full-frame ignore box, image 1 has no positive
            (1, 0, 0.80, 0.80, 0.10, 0.10)]      # ... except this one
    batch = _batch(rows)
    preds_a = _forward(model, img)
    loss_a, items_a = tr.IgnoreLoss(model)(preds_a, batch)
    loss_a.sum().backward()
    preds_b = _forward(model, img)
    stock = v8DetectionLoss(model)
    loss_b, items_b = stock(preds_b, _positives(batch))
    loss_b.sum().backward()
    (fg, *_), _, _ = stock.get_assigned_targets_and_loss({k: (v.detach() if torch.is_tensor(v) else [f.detach() for f in v])
                                                          for k, v in preds_b.items()}, _positives(batch))
    anchors, strides = make_anchors(preds_b["feats"], stock.stride, 0.5)
    region = _direct_region((anchors * strides).numpy(), rows, 2, 160, 160)
    masked = torch.from_numpy(region) & ~fg.bool()
    assert masked.sum() > 100 and (torch.from_numpy(region) & fg.bool()).any()     # positives inside regions still train
    ga, gb = preds_a["scores"].grad, preds_b["scores"].grad                         # (batch, classes, anchors)
    assert torch.equal(ga[:, 0][masked], torch.zeros(int(masked.sum())))
    assert torch.allclose(ga[:, 0][~masked], gb[:, 0][~masked], rtol=0, atol=1e-9)  # same normaliser Z_cls elsewhere
    assert (gb[:, 0][masked] != 0).all()                                            # the stock loss trains them as background
    assert torch.equal(items_a["box_loss"], items_b["box_loss"]) and torch.equal(items_a["dfl_loss"], items_b["dfl_loss"])
    assert items_a["cls_loss"] < items_b["cls_loss"]


def test_region_masks_match_direct_loops():
    rng = np.random.default_rng(3)
    for _ in range(20):
        n_img, w, h = 3, 96, 64
        rows = [(int(rng.integers(0, n_img)), int(rng.integers(1, 3)), *rng.uniform(0.1, 0.9, 2), *rng.uniform(0.05, 0.8, 2))
                for _ in range(int(rng.integers(1, 6)))]
        anchors = np.stack(np.meshgrid(np.arange(4, w, 8) + 0.5, np.arange(4, h, 8) + 0.5), -1).reshape(-1, 2)
        t = torch.tensor(rows, dtype=torch.float32)
        ign, neg = tr.region_masks(torch.from_numpy(anchors).float(), t[:, 0], t[:, 1], t[:, 2:6], n_img, (w, h))
        assert np.array_equal((ign & ~neg).numpy(), _direct_region(anchors, rows, n_img, w, h))


# ----------------------------------------------------------------------------- augmentation
def _write_set(root: Path, n: int, w: int, h: int, regions: bool, seed: int = 0):
    """Noise images (values 0 to 99, never the padding value 114) with a drone patch (200) and a negative patch (250);
    every label file holds a full-frame ignore box when regions is True."""
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        im = rng.integers(0, 100, (h, w, 3), dtype=np.uint8)
        lines = ["1 0.5 0.5 1.0 1.0"] if regions else []
        for c, value in ((0, 200), (2, 250)):
            bw, bh = int(rng.integers(12, 30)), int(rng.integers(12, 30))
            x1, y1 = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
            im[y1:y1 + bh, x1:x1 + bw] = value
            lines.append(f"{c} {(x1 + bw / 2) / w:.6f} {(y1 + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        cv2.imwrite(str(root / "images" / f"im{i:03d}.png"), im)
        (root / "labels" / f"im{i:03d}.txt").write_text("\n".join(lines))


def _dataset(cls, root, imgsz):
    hyp = get_cfg(overrides={"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "mosaic": 1.0, "fliplr": 0.5, "flipud": 0.5,
                             "scale": 0.5, "translate": 0.1})
    ds = cls(img_path=str(root / "images"), imgsz=imgsz, augment=True, hyp=hyp, rect=False, batch_size=4, stride=32,
             pad=0.0, data={"names": dict(tr.TARGET_NAMES) if cls is YOLODataset else dict(tr.MODEL_NAMES), "channels": 3})
    ds.transforms.transforms = [t for t in ds.transforms.transforms               # geometry only: no colour changes
                                if type(t).__name__ not in ("Albumentations", "RandomHSV")]
    return ds


def _sample_boxes(sample):
    img = sample["img"].numpy().transpose(1, 2, 0)
    h, w = img.shape[:2]
    b = sample["bboxes"].numpy().reshape(-1, 4) * np.array([w, h, w, h])
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    return img, sample["cls"].numpy().reshape(-1).astype(int), xyxy


def _coverage(img, cls, xyxy):
    """Share of image (non-padding) pixels outside every ignore box, and share of padding pixels inside ignore boxes."""
    content = ~(img == PAD).all(-1)
    cover = np.zeros(content.shape, bool)
    for c, (x1, y1, x2, y2) in zip(cls, xyxy):
        if c == tr.CLS_IGN:
            cover[int(round(y1)):int(round(y2)), int(round(x1)):int(round(x2))] = True
    out = (content & ~cover).sum() / max(content.sum(), 1)
    pad_in = (~content & cover).sum() / max(cover.sum(), 1)
    return out, pad_in


def test_regions_stay_aligned_and_survive_mosaic(tmp_path):
    _write_set(tmp_path, 12, 320, 192, regions=True)
    results = {}
    for cls in (tr.TargetDataset, YOLODataset):
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        ds = _dataset(cls, tmp_path, 320)
        outside, padding_inside, multi, means = [], [], 0, {0: [], 2: []}
        for i in range(80):
            img, c, xyxy = _sample_boxes(ds[i % len(ds)])
            o, p = _coverage(img, c, xyxy)
            outside.append(o); padding_inside.append(p)
            multi += int((c == tr.CLS_IGN).sum() >= 2)
            for k, (x1, y1, x2, y2) in zip(c, xyxy):
                if k in means and (x2 - x1) * (y2 - y1) >= 36:
                    means[k].append(img[int(y1) + 1:int(y2) - 1, int(x1) + 1:int(x2) - 1].mean())
        results[cls.__name__] = (np.array(outside), np.array(padding_inside), multi, means)
    outside, padding_inside, multi, means = results["TargetDataset"]
    assert outside.max() < 0.01                       # every image pixel lies inside an ignore box
    assert padding_inside.max() < 0.01                # ignore boxes do not spill onto the padding
    assert multi > 20                                 # full-frame boxes survive mosaic as quadrants
    assert min(means[0]) > 180 and min(means[2]) > 230   # positives and negatives stay on their patches
    stock_outside = results["YOLODataset"][0]
    assert (stock_outside > 0.01).sum() > 0           # the stock filter drops regions that still show image


# ----------------------------------------------------------------------------- FedAvg and the step schedule
def test_fedavg_weights_and_batchnorm():
    a, b = tr.build_model(CFG).state_dict(), tr.build_model(CFG).state_dict()
    torch.manual_seed(5)
    b = {k: (v + torch.randn_like(v)) if torch.is_floating_point(v) else v + 3 for k, v in b.items()}
    avg = tr.fedavg([a, b], [1, 3])
    assert list(avg) == list(a)
    for k in a:
        if torch.is_floating_point(a[k]):
            assert torch.allclose(avg[k], 0.25 * a[k] + 0.75 * b[k], atol=1e-6)
        elif k.endswith("num_batches_tracked"):
            assert int(avg[k]) == 0
    assert any(k.endswith("running_mean") for k in avg) and any(k.endswith("running_var") for k in avg)
    same = tr.fedavg([a, a, a], [5, 1, 2])
    assert all(torch.equal(same[k], a[k]) for k in a if torch.is_floating_point(a[k]))
    with pytest.raises(ValueError):
        tr.fedavg([a, b], [1, 0])


def test_step_schedule_follows_one_linear_schedule():
    K, E, lr0, lrf = 5, 2, 0.002, 0.01
    for k in range(K):
        lr0_k, lrf_k = tr.step_schedule(k, K, E, lr0, lrf)
        for e in range(E):
            within = lr0_k * (max(1 - e / E, 0) * (1 - lrf_k) + lrf_k)          # Ultralytics' linear schedule
            assert within == pytest.approx(tr.linear_lr(k * E + e, lr0, lrf, K * E), rel=1e-12)
    o = [tr.step_overrides(k, K, E, {"lr0": lr0, "lrf": lrf}) for k in range(K)]
    assert o[0]["warmup_epochs"] == 1.0 and all(x["warmup_epochs"] == 0 for x in o[1:])
    assert all(x["close_mosaic"] == 0 for x in o[:-1]) and o[-1]["close_mosaic"] == E


# ----------------------------------------------------------------------------- a short training run
def test_local_step_trains_with_the_ignore_loss(tmp_path):
    _write_set(tmp_path / "set", 8, 96, 64, regions=True, seed=4)
    yaml = tmp_path / "data.yaml"
    yaml.write_text(f"train: {tmp_path / 'set' / 'images'}\nval: {tmp_path / 'set' / 'images'}\nnames:\n  0: drone\nchannels: 3\n")
    torch.manual_seed(2)
    start = tr.build_model(CFG)
    start.load(tr.DetectionModel("yolo11n.yaml", nc=80, verbose=False), verbose=False)   # as from a COCO checkpoint:
    assert start.model[-1].cv3[0][-1].in_channels == 80                              # the class branch keeps width 80
    tr.save_checkpoint(start, tmp_path / "start.pt", {"imgsz": 64})
    state, record = tr.local_step(tmp_path / "start.pt", yaml, tmp_path / "runs" / "s", {
        "imgsz": 64, "batch": 4, "workers": 0, "device": "cpu", "epochs": 1, "seed": 0, "optimizer": "AdamW",
        "lr0": 0.002, "lrf": 0.01, "warmup_epochs": 0.0, "close_mosaic": 0, "amp": False, "cache": False})
    assert record["criterion"] == "IgnoreLoss" and record["train_images"] == 8
    before = start.state_dict()
    assert list(state) == list(before)
    assert all(torch.isfinite(v).all() for v in state.values() if torch.is_floating_point(v))
    assert any(not torch.equal(state[k], before[k]) for k in state if torch.is_floating_point(state[k]))
    loaded, meta = tr.load_state(tmp_path / "start.pt")
    assert tr.state_hash(loaded) == meta["state_hash"] == tr.state_hash(before)
    template = tr.load_model(tmp_path / "start.pt")
    after = tr.with_state(template, state)                       # the trained weights fit the starting architecture
    tr.save_checkpoint(after, tmp_path / "after.pt", {"imgsz": 64})
    assert tr.state_hash(tr.load_state(tmp_path / "after.pt")[0]) == tr.state_hash(state)
    avg = tr.fedavg([state, before], [1, 1])
    assert tr.with_state(template, avg) is not None


# ----------------------------------------------------------------------------- AP
def test_ap_matches_ultralytics_interpolation():
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(1, 40)); n_gt = int(rng.integers(1, 30))
        tp = rng.random(n) < 0.5
        conf = rng.random(n)
        order = np.argsort(-conf, kind="stable")
        tpc = np.cumsum(tp[order]); fpc = np.cumsum(~tp[order])
        rec, prec = tpc / (n_gt + 1e-16), tpc / (tpc + fpc)
        assert ev.compute_ap(rec, prec) == pytest.approx(float(ul_compute_ap(rec, prec)[0]), abs=1e-12)
        assert ev.average_precision(tp, conf, n_gt)[0] == pytest.approx(ev.compute_ap(rec, prec), abs=1e-12)


def test_matching_and_size_groups():
    gt = np.array([[0, 0, 10, 10], [100, 100, 140, 140]], float)
    pred = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [100, 100, 140, 141], [300, 300, 320, 320]], float)
    conf = np.array([0.6, 0.9, 0.8, 0.7])
    assert ev.match_frame(pred, conf, gt, 0.5).tolist() == [-1, 0, 1, -1]        # the more confident duplicate wins
    assert ev.size_group(np.array([5, 16, 31.9, 32])).tolist() == ["tiny", "small", "small", "medium"]
    import pandas as pd
    preds = pd.DataFrame({"frame_id": ["a"] * 4, "x1": pred[:, 0], "y1": pred[:, 1], "x2": pred[:, 2], "y2": pred[:, 3], "conf": conf})
    gts = pd.DataFrame({"frame_id": ["a", "a"], "x1": gt[:, 0], "y1": gt[:, 1], "x2": gt[:, 2], "y2": gt[:, 3]})
    p, g = ev.match_all(preds, gts, ["a"])
    t = ev.ap_table(p, g).set_index("size_group")
    assert t.loc["all", "drones"] == 2 and t.loc["tiny", "drones"] == 1 and t.loc["medium", "drones"] == 1
    assert t.loc["medium", "predictions"] == 1              # the unmatched 20-pixel box is small, not medium
    assert t.loc["all", "recall_all_predictions"] == 1.0
    assert ev.average_precision(np.zeros(0, bool), np.zeros(0), 6) == (0.0, 0.0)   # drones but no prediction
