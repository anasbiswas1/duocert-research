"""CPU tests of the data pipeline on synthetic data in every site format, plus the grouping rules on the real names
of the Drone-vs-Bird videos and Anti-UAV410 sequences. Run: python -m pytest -q tests"""
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TMP = Path(tempfile.mkdtemp(prefix="duocert_test_"))
os.environ["DUOCERT_DRIVE_ROOT"] = str(TMP / "drive")
os.environ["DUOCERT_REPO_ROOT"] = str(TMP / "drive" / "repo")
os.environ["DUOCERT_LOCAL"] = str(TMP / "local")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
importlib.reload(config)
import cards, completeness, sites, splits, store, yolo_io  # noqa: E402
for _m in (sites, store, splits, completeness, cards, yolo_io):
    importlib.reload(_m)
from real_names import A410_TEST, A410_TRAIN, A410_VAL, DVB_NAMES  # noqa: E402

config.ensure_dirs()
RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------- synthetic data
def _img(w=320, h=240, seed=0, base=None):
    import cv2
    r = np.random.default_rng(seed)
    im = r.integers(0, 255, (h, w, 3), dtype=np.uint8) if base is None else base.copy()
    return im


def _write_jpg(path, im):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), im)


def _voc(path, w, h, boxes):
    objs = "".join(f"<object><name>{n}</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax><ymax>{d}</ymax>"
                   f"</bndbox></object>" for n, a, b, c, d in boxes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<annotation><size><width>{w}</width><height>{h}</height></size>{objs}</annotation>")


def _video(path, n, w=320, h=240, fps=25):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n):
        im = np.full((h, w, 3), (i * 7) % 255, dtype=np.uint8)
        vw.write(im)
    vw.release()


def make_s1(root: Path):
    """DUT-like: train/val/test folders with img/ and xml/; one test image is a near copy of a train image."""
    base = _img(seed=99)
    for split, n in (("train", 6), ("val", 2), ("test", 3)):
        for i in range(n):
            if split == "train" and i == 0:
                im = base
            elif split == "test" and i == 0:
                im = base.copy(); im[0, 0] = 0          # near duplicate of train/00000
            else:
                im = _img(seed=hash((split, i)) % 10000)
            _write_jpg(root / split / "img" / f"{i:05d}.jpg", im)
            _voc(root / split / "xml" / f"{i:05d}.xml", 320, 240,
                 [("UAV", 10, 10, 40, 30), ("UAV", 300, 200, 400, 260)] if i % 2 == 0 else [])
    _write_jpg(root / "train" / "img" / "orphan.jpg", _img(seed=5))   # no annotation: skipped


def make_dvb(root: Path):
    for name, n in (("gopro_001", 30), ("gopro_002", 20), ("GOPR5842_002", 25)):
        _video(root / f"{name}.mp4", n)
        lines = []
        for f in range(n - 3):                          # last 3 frames unannotated
            lines.append(f"{f} 1 50 60 20 10 drone" if f % 2 == 0 else f"{f} 0")
        (root / f"{name}.txt").write_text("\n".join(lines))


def make_antiuav(root4: Path, root5: Path):
    seqs = {"train": ["20190925_101846_1_1", "20190925_101846_1_2", "20190926_111111_1_1"],
            "val": ["20190926_222222_1_1"], "test": ["20190927_333333_1_1"]}
    for split, names in seqs.items():
        for s in names:
            d = root4 / split / s
            _video(d / "RGB.mp4", 15, w=192, h=108)
            exist = [1] * 15
            exist[3] = 0
            rect = [[20, 30, 10, 8] if e else [] for e in exist]
            (d / "RGB_label.json").write_text(json.dumps({"exist": exist, "gt_rect": rect}))
    seqs5 = {"train": ["20190927_333333_1_2", "20190926_111111_1_2", "01_4485_1167-2666"],
             "val": ["new10_train_newfix"], "test": ["01_4485_2985-4484", "3700000000002_130905_1"]}
    for split, names in seqs5.items():
        for s in names:
            d = root5 / split / s
            for i in range(10):
                _write_jpg(d / f"{i + 1:06d}.jpg", _img(64, 48, seed=i))
            (d / "IR_label.json").write_text(json.dumps({"exist": [1] * 10, "gt_rect": [[5, 6, 7, 8]] * 10}))


# ----------------------------------------------------------------------------- grouping on real names
def test_dvb_groups_real_names():
    g = {n: splits.dvb_group(n) for n in DVB_NAMES}
    assert len({g[n] for n in DVB_NAMES if n.startswith("00_")}) == 1
    assert g["2019_08_19_GOPR5869_1530_phantom"] == g["2019_08_19_GP015869_1520_inspire"]
    assert g["2019_08_19_C0001_5319_phantom"] != g["2019_08_19_GOPR5869_1530_phantom"]
    assert g["GOPR5842_002"] == g["GOPR5842_007"] != g["GOPR5843_002"]
    assert g["matrice_600_2"] == g["matrice_600_3"]
    assert g["parrot_disco_distant_cross"] == g["parrot_disco_distant_cross_3"]
    assert g["dji_matrice_210_sky"] != g["dji_matrice_210_mountain"]
    assert len(set(g.values())) < len(DVB_NAMES)


def test_antiuav410_official_split_leak_real_names():
    official = {**{n: "train" for n in A410_TRAIN}, **{n: "val" for n in A410_VAL}, **{n: "test" for n in A410_TEST}}
    fr = pd.DataFrame({"frame_id": list(official), "site": "S5", "recording": list(official),
                       "official_split": list(official.values())})
    fr["group"] = [splits.antiuav_group(r) for r in fr.recording]
    assert fr.group.nunique() == 122
    out = splits.split_frames(fr, "S5", official_test=True)
    assert splits.crossing_groups(out) == []
    assert splits.official_test_intact(out)
    assert int((out.partition == "excluded").sum()) == 11
    assert set(out.partition) == {"seed", "stream", "dev", "test", "excluded"}
    assert (out.loc[out.partition == "stream", "round"].between(2, 5)).all()


def test_assign_quota_and_determinism():
    sizes = pd.Series(RNG.integers(5, 50, 300), index=[f"g{i}" for i in range(300)])
    a1 = splits.assign(sizes, config.SPLIT_FRACTIONS, "x")
    a2 = splits.assign(sizes, config.SPLIT_FRACTIONS, "x")
    assert a1 == a2
    share = sizes.groupby(pd.Series(a1)).sum() / sizes.sum()
    for p, f in config.SPLIT_FRACTIONS.items():
        assert abs(share[p] - f) < 0.02


def test_near_duplicate_groups_and_separation():
    base = int("0f0f0f0f0f0f0f0f", 16)
    hs = [base, base ^ 0b111, base ^ (0xFFFF << 20), base ^ (0xFFFF << 20) ^ 1, int("ffffffff00000000", 16)]
    fr = pd.DataFrame({"frame_id": [f"S1/all/{i}/000000" for i in range(5)], "recording": [f"all/z{i}" for i in (0, 9, 3, 7, 5)],
                       "phash": [f"{h:016x}" for h in hs], "official_split": None})
    g = splits.near_duplicate_groups(fr, chain=0)
    assert g[0] == g[1] and g[2] == g[3] and len(set(g)) == 3
    fr["group"] = g
    out = splits.split_frames(fr, "S3", official_test=False)
    assert splits.cross_partition_duplicates(out) == 0


# ----------------------------------------------------------------------------- readers and the frame store
def test_voc_site_store_and_split():
    make_s1(config.RAW / "S1")
    recs, st = sites.read("S1")
    assert st["no_annotation"] == 1 and len(recs) == 11
    meta = store.build_site("S1", recs, st, workers=1, log=lambda *a: None)
    fr, bx = store.load("S1")
    assert len(fr) == 11 and meta["boxes_dropped"] == 0 and meta["boxes_outside"] == 6
    assert (bx.x2 <= 320).all() and (bx.y2 <= 240).all()                       # clipped to the frame
    row = fr[fr.recording == "train/00002"].iloc[0]
    assert store.read_bytes(row) == (config.RAW / "S1" / "train" / "img" / "00002.jpg").read_bytes()
    out = splits.split_site("S1", fr)                       # S1 is split by groups over all images
    assert splits.crossing_groups(out) == []
    assert not out.official_test_kept.any() and (out.partition != "excluded").all()
    near = out[out.recording.isin(["train/00000", "test/00000"])]
    assert near.group.nunique() == 1 and near.partition.nunique() == 1
    assert splits.cross_partition_duplicates(out) == 0
    kept = splits.split_frames(out.drop(columns=["partition", "round"]), "S1", official_test=True)
    assert splits.official_test_intact(kept)                # the published-test rule, as used for Anti-UAV
    near = kept[kept.recording.isin(["train/00000", "test/00000"])]
    assert set(near.partition) == {"test", "excluded"}
    assert splits.cross_partition_duplicates(kept) == 0
    assert store.build_site("S1", recs, st, workers=1, log=lambda *a: None)["frames"] == 11   # cached


def test_dvb_video_store_resume_and_pool():
    make_dvb(config.RAW / "S2")
    recs, st = sites.read("S2")
    assert len(recs) == 3
    store.build_site("S2", recs[:1], st, workers=1, log=lambda *a: None)       # partial build, then resume
    (config.MANIFESTS / "S2_DONE.json").unlink()
    meta = store.build_site("S2", recs, st, workers=2, log=lambda *a: None)
    fr, bx = store.load("S2")
    assert fr.frame_id.is_unique
    want = sum(len([i for i in range(0, len(r.labels), 5) if r.labels[i] is not None]) for r in recs)
    assert len(fr) == want == meta["frames"]
    assert set(fr.src_index % 5) == {0}
    assert (fr.n_drone == (fr.src_index % 2 == 0)).all()
    im = store.read_image(fr.iloc[0])
    assert im.shape == (240, 320, 3)
    out = splits.split_site("S2", fr)
    assert splits.crossing_groups(out) == []
    assert out.loc[out.recording.str.startswith("gopro"), "group"].nunique() == 1


def test_sot_json_exist_and_xywh(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"exist": [1, 0, 1], "gt_rect": [[10, 20, 30, 40], [], [0, 0, 0, 0]]}))
    lab = sites.parse_sot_json(p)
    assert lab[0] == [("drone", 10.0, 20.0, 40.0, 60.0)] and lab[1] == [] and lab[2] is None


def test_antiuav_joint_split():
    make_antiuav(config.RAW / "S4", config.RAW / "S5")
    built = {}
    for s in ("S4", "S5"):
        recs, st = sites.read(s)
        store.build_site(s, recs, st, workers=1, log=lambda *a: None)
        built[s] = store.load(s)[0]
    assert set(built["S4"].official_split) == {"train", "val", "test"}
    assert (built["S4"].groupby("recording").size() == 3).all()               # 15 frames at 25 fps, frame 3 empty
    out = splits.split_joint("antiuav", built)
    both = pd.concat(out.values())
    assert splits.crossing_groups(both) == []
    for s in out:
        assert splits.official_test_intact(out[s])
    # 20190927_333333 is official test at S4, so the S5 sequence of that recording is excluded
    assert set(out["S5"].loc[out["S5"].recording == "20190927_333333_1_2", "partition"]) == {"excluded"}
    # 01_4485 is official test at S5 through 01_4485_2985-4484, so its train clip is excluded
    assert set(out["S5"].loc[out["S5"].recording == "01_4485_1167-2666", "partition"]) == {"excluded"}


def test_frozen_splits(tmp_path):
    fr = pd.DataFrame({"frame_id": [f"S9/r{i}/000000" for i in range(20)], "site": "S9",
                       "recording": [f"r{i}" for i in range(20)], "official_split": None})
    fr["group"] = fr.recording
    out = splits.split_frames(fr, "S9", official_test=False)
    first = splits.apply_frozen("S9", fr, out)
    again = splits.apply_frozen("S9", fr, splits.split_frames(fr, "S9x", official_test=False))
    assert (first.set_index("frame_id").partition == again.set_index("frame_id").partition).all()
    with pytest.raises(RuntimeError):
        splits.apply_frozen("S9", fr.iloc[:10], out.iloc[:10])
    config.SPLIT_VERSION["S9"] = 2                          # a raised version rewrites the committed split once
    new = splits.split_frames(fr, "S9x", official_test=False)
    second = splits.apply_frozen("S9", fr, new, log=lambda *a: None)
    assert (second.set_index("frame_id").partition == new.set_index("frame_id").partition).all()
    third = splits.apply_frozen("S9", fr, out, log=lambda *a: None)
    assert (third.set_index("frame_id").partition == new.set_index("frame_id").partition).all()
    assert int(pd.read_csv(splits.frozen_path("S9")).split_version.iloc[0]) == 2
    del config.SPLIT_VERSION["S9"]
    splits.frozen_path("S9").unlink()


# ----------------------------------------------------------------------------- YOLO format and the screen
def test_yolo_materialize_and_validate(tmp_path):
    fr, bx = store.load("S1")
    paths = yolo_io.materialize(fr, bx, tmp_path / "y", store.read_bytes)
    assert len(paths) == len(fr)
    v = yolo_io.validate_dir(tmp_path / "y")
    assert v["bad_lines"] == 0 and v["label_lines"] == int((bx.cls == "drone").sum())
    pytest.importorskip("ultralytics")
    r = yolo_io.ultralytics_load(tmp_path / "y")
    assert r["images"] == len(fr) and r["boxes"] == v["label_lines"]


def test_screen_flags_with_fake_detector(tmp_path):
    fr, bx = store.load("S1")
    smp = completeness.sample(fr, "S1", n=5)

    def fake(images):
        return [np.array([[10, 10, 40, 30, 0.9], [100, 100, 140, 130, 0.8], [101, 101, 141, 131, 0.7]])
                for _ in images]
    review = config.COMPLETENESS_REVIEW.pop("S1", None)       # the flag path, as for a site not yet reviewed
    try:
        flags, rec, summary = completeness.screen("S1", smp, bx, fake, store.read_image)
    finally:
        if review is not None:
            config.COMPLETENESS_REVIEW["S1"] = review
    assert summary["frames_flagged"] == len(smp)
    # one flag per frame at (100, 100) after merging the duplicate prompt detection, plus (10, 10) on empty frames
    assert len(flags) == len(smp) + int((smp.n_drone == 0).sum())
    labelled = smp.frame_id.isin(bx.frame_id)
    assert summary["labelled_drones"] == int(bx[bx.frame_id.isin(smp.frame_id)].shape[0])
    assert summary["verdict"] == "flagged frames await visual review"
    n = completeness.review_sheet("S1", flags, bx, smp, store.read_image, tmp_path / "sheet.jpg")
    assert n == len(flags) and (tmp_path / "sheet.jpg").exists()
    assert labelled.any()


def test_cards_and_figure(tmp_path):
    fr, bx = store.load("S1")
    out = splits.split_site("S1", fr)
    c = cards.card("S1", out, bx, json.loads(store.done_marker("S1").read_text()))
    assert c["frames"] == len(fr) and c["frames_test"] + c["frames_excluded"] + c["frames_seed"] \
        + c["frames_stream"] + c["frames_dev"] == len(fr)
    t = cards.partition_table(out, bx)
    assert t.frames.sum() == len(fr)
    cards.size_figure({"S1": bx, "S2": store.load("S2")[1]}, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 10000


def test_screen_weak_detector_does_not_certify():
    fr, bx = store.load("S1")
    smp = completeness.sample(fr, "S1", n=5)
    flags, rec, summary = completeness.screen("S1", smp, bx, lambda ims: [np.zeros((0, 5)) for _ in ims], store.read_image)
    assert summary["frames_flagged"] == 0 and summary["screen_recall"] == 0.0
    assert summary["certificates"] == "C1, C2, C3" and summary["verdict"].startswith("reviewed by eye")   # S1 reviewed
    config.COMPLETENESS_REVIEW.pop("S1")
    try:
        flags, rec, summary = completeness.screen("S1", smp, bx, lambda ims: [np.zeros((0, 5)) for _ in ims],
                                                  store.read_image)
        assert summary["certificates"] == "C1 (C2 and C3 after review)"
    finally:
        importlib.reload(config)


def test_extract_falls_back_to_7z(tmp_path, monkeypatch):
    import shutil as _sh
    if _sh.which("7z") is None:
        pytest.skip("7z not installed")
    src = tmp_path / "a"; (src / "d").mkdir(parents=True); (src / "d" / "f.txt").write_text("x")
    archive = tmp_path / "x.zip"
    import zipfile
    with zipfile.ZipFile(archive, "w") as z:
        z.write(src / "d" / "f.txt", "d/f.txt")
    real = sites.subprocess.run
    def fake(cmd, *a, **k):                      # unzip fails as it does on some cloud-written zips
        if cmd[0] == "unzip":
            return real(["sh", "-c", "exit 9"], *a, **k)
        return real(cmd, *a, **k)
    monkeypatch.setattr(sites.subprocess, "run", fake)
    sites._extract_one(archive, tmp_path / "out")
    assert (tmp_path / "out" / "d" / "f.txt").read_text() == "x"


def test_review_grids(tmp_path):
    fr, bx = store.load("S1")
    paths = completeness.review_grids("S1", fr.head(6), bx, store.read_image, tmp_path)
    assert len(paths) == 2 and all(p.exists() for p in paths)
