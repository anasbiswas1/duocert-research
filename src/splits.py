"""Recording-level splits (plan v2, Section 7.2).

Frames are grouped first: by source recording for video sites (clips cut from one recording share a group), and by
near-duplicate image groups for image sites (perceptual hash). Whole groups are then assigned to seed, stream,
development and test, and stream groups to rounds 2 to 5. Published test splits are kept: every official test frame
is in the test partition, and any other frame whose group contains an official test frame is excluded, so no group
crosses partitions and the published test set is unchanged. Sites that share recordings (Anti-UAV RGB and
Anti-UAV410) are assigned together, so a recording has the same partition and round at both sites.

Assignment is deterministic: groups are visited in an order fixed by a hash of the seed and the group name, and each
goes to the partition with the largest remaining frame quota that it fits, or the largest quota if it fits none.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

import config

PARTITIONS = ("seed", "stream", "dev", "test")


# ----------------------------------------------------------------------------- group keys
def antiuav_group(name: str) -> str:
    """Anti-UAV and Anti-UAV410 sequence names encode the source recording: 20190925_101846_1_2 (date, time, camera,
    clip), 3700000000002_130905_1 (device, time, clip), 01_4485_1167-2666 (scene, video, frame range), new10_train-new."""
    for pat in (r"^(\d{8}_\d{6})_\d+_\d+$", r"^(\d{13}_\d{6})_\d+$", r"^(\d{2}_\d{4})_\d{4}[-_]\d{4}$", r"^(new\d+)_"):
        m = re.match(pat, name)
        if m:
            return m.group(1)
    return name


def dvb_group(name: str) -> str:
    """Drone-vs-Bird video names: clips cut from one camera file share a group (2019_08_19_C0001_5319_phantom,
    GOPR5842_002, GP015869 = chapter of GOPR5869, 00_01_52_to_00_01_58), and numbered takes of one session share a
    group (matrice_600_2, gopro_003)."""
    n = name.lower()
    if re.match(r"^\d\d_\d\d_\d\d_to_\d\d_\d\d_\d\d", n):
        return "timecut"
    n = re.sub(r"gp\d\d(\d{4})", r"gopro\1", n)
    n = re.sub(r"gopr(\d{4})", r"gopro\1", n)
    m = re.match(r"^(\d{4}_\d{2}_\d{2}_(?:c\d{4}|gopro\d{4}))", n)
    if m:
        return m.group(1)
    m = re.match(r"^(gopro\d{4})", n)
    if m:
        return m.group(1)
    n = re.sub(r"_cut$", "", n)
    return re.sub(r"(_\d+)+$", "", n)


def recording_group(site: str, name: str) -> str:
    reader = config.SITES[site]["reader"]
    if reader in ("antiuav_rgbt", "antiuav410"):
        return antiuav_group(name)
    if reader == "dvb":
        return dvb_group(name)
    return name


# ----------------------------------------------------------------------------- near-duplicate groups (image sites)
def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)


def hashes(frames: pd.DataFrame) -> np.ndarray:
    return np.array([int(h, 16) for h in frames.phash], dtype=np.uint64)


class _UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_duplicate_groups(frames: pd.DataFrame, dup: int = None, chain: int = None, chunk: int = 1024) -> np.ndarray:
    """Group id per frame: union of all pairs at Hamming distance <= dup, and of neighbours in natural file order at
    distance <= chain. The group id is the smallest frame_id of the group (stable when frames are unchanged)."""
    dup = config.PHASH_DUP if dup is None else dup
    chain = config.PHASH_CHAIN if chain is None else chain
    h = hashes(frames)
    n = len(h)
    uf = _UF(n)
    for s in range(0, n, chunk):
        d = _popcount(h[s:s + chunk, None] ^ h[None, :])
        ii, jj = np.nonzero(d <= dup)
        for i, j in zip(ii + s, jj):
            if i < j:
                uf.union(i, j)
    key = [[int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", r)] for r in frames.recording]
    order = sorted(range(n), key=lambda i: key[i])
    for a, b in zip(order[:-1], order[1:]):
        if _popcount(np.array([h[a] ^ h[b]], dtype=np.uint64))[0] <= chain:
            uf.union(a, b)
    roots = np.array([uf.find(i) for i in range(n)])
    fid = frames.frame_id.to_numpy()
    rep = pd.Series(fid).groupby(roots).transform("min").to_numpy()
    return rep


def cross_partition_duplicates(frames: pd.DataFrame, dup: int = None, chunk: int = 1024) -> int:
    """Independent check: pairs of frames in different partitions (excluded frames ignored) at distance <= dup."""
    dup = config.PHASH_DUP if dup is None else dup
    f = frames[frames.partition != "excluded"]
    h = hashes(f)
    part = f.partition.to_numpy()
    bad = 0
    for s in range(0, len(h), chunk):
        d = _popcount(h[s:s + chunk, None] ^ h[None, :])
        ii, jj = np.nonzero(d <= dup)
        bad += int(np.sum(part[ii + s] != part[jj]))
    return bad // 2


# ----------------------------------------------------------------------------- assignment
def _order(salt: str, keys) -> list:
    return sorted(keys, key=lambda k: hashlib.sha256(f"{config.SEED}|{salt}|{k}".encode()).hexdigest())


def assign(groups: pd.Series, fractions: dict, salt: str) -> dict:
    """groups: frames per group. Returns group -> label for the labels in fractions."""
    total = float(groups.sum())
    target = {p: f * total for p, f in fractions.items()}
    got = {p: 0.0 for p in fractions}
    out = {}
    for g in _order(salt, groups.index):
        n = float(groups[g])
        room = {p: target[p] - got[p] for p in fractions}
        fits = [p for p in fractions if room[p] >= n]
        p = max(fits or list(fractions), key=lambda q: room[q])
        out[g] = p
        got[p] += n
    return out


def split_frames(frames: pd.DataFrame, salt: str, official_test: bool) -> pd.DataFrame:
    """frames: needs columns group, official_split. Adds partition and round."""
    f = frames.copy()
    has_test = official_test and (f.official_split == "test").any()
    f["partition"] = ""
    if has_test:
        test_groups = set(f.loc[f.official_split == "test", "group"])
        in_test_group = f.group.isin(test_groups)
        f.loc[in_test_group & (f.official_split == "test"), "partition"] = "test"
        f.loc[in_test_group & (f.official_split != "test"), "partition"] = "excluded"
        rest = f[~in_test_group]
        s = sum(config.SPLIT_FRACTIONS[p] for p in ("seed", "stream", "dev"))
        fractions = {p: config.SPLIT_FRACTIONS[p] / s for p in ("seed", "stream", "dev")}
    else:
        rest = f
        fractions = dict(config.SPLIT_FRACTIONS)
    sizes = rest.groupby("group").size()
    amap = assign(sizes, fractions, salt) if len(sizes) else {}
    f.loc[rest.index, "partition"] = rest.group.map(amap)
    stream = f[f.partition == "stream"]
    rsizes = stream.groupby("group").size()
    rmap = assign(rsizes, {r: 1 / len(config.STREAM_ROUNDS) for r in config.STREAM_ROUNDS}, salt + "|rounds") \
        if len(rsizes) else {}
    f["round"] = 0
    f.loc[f.partition == "seed", "round"] = 1
    f.loc[stream.index, "round"] = stream.group.map(rmap).astype(int)
    f["official_test_kept"] = bool(has_test)
    return f


def split_site(site: str, frames: pd.DataFrame) -> pd.DataFrame:
    cfg = config.SITES[site]
    f = frames.copy()
    if cfg["grouping"] == "near_duplicate":
        f["group"] = near_duplicate_groups(f)
    else:
        f["group"] = [recording_group(site, r) for r in f.recording]
    if cfg["role"] == "unseen":
        f["partition"], f["round"], f["official_test_kept"] = "test", 0, False
        return f
    return split_frames(f, site, cfg["official_test"])


def split_joint(name: str, site_frames: dict) -> dict:
    """Sites sharing recordings: one assignment over the union of their groups; official test frames of each site
    stay test, and every other frame of a group that holds official test frames at either site is excluded."""
    parts = []
    for site, fr in site_frames.items():
        g = fr.copy()
        g["group"] = [recording_group(site, r) for r in g.recording]
        parts.append(g)
    allf = pd.concat(parts, ignore_index=True)
    out = split_frames(allf, name, any(config.SITES[s]["official_test"] for s in site_frames))
    return {site: out[out.site == site].reset_index(drop=True) for site in site_frames}


# ----------------------------------------------------------------------------- checks
def crossing_groups(frames: pd.DataFrame) -> list:
    f = frames[frames.partition != "excluded"]
    n = f.groupby("group").partition.nunique()
    return n[n > 1].index.tolist()


def official_test_intact(frames: pd.DataFrame) -> bool:
    if not frames.get("official_test_kept", pd.Series([False])).any():
        return True
    return bool((frames.loc[frames.official_split == "test", "partition"] == "test").all())


SPLIT_COLS = ["frame_id", "site", "recording", "group", "official_split", "partition", "round", "split_version"]


def frozen_path(site: str):
    return config.REPORTS / f"00_splits_{site}.csv.gz"


def apply_frozen(site: str, frames: pd.DataFrame, computed: pd.DataFrame, log=print) -> pd.DataFrame:
    """Splits are written once. A committed split file is reused when it covers exactly the same frames and carries
    the site's current config.SPLIT_VERSION; a raised version rewrites it once (a deliberate change of split rule);
    a frame mismatch stops the run instead of silently re-splitting."""
    p = frozen_path(site)
    version = config.SPLIT_VERSION.get(site, 1)
    computed = computed.assign(split_version=version)
    old = pd.read_csv(p, dtype={"official_split": object}) if p.exists() else None
    old_version = int(old["split_version"].iloc[0]) if old is not None and "split_version" in old and len(old) else 1
    if old is not None and old_version != version:
        log(f"{site}: split rule changed (version {old_version} -> {version}), committed split rewritten")
        old = None
    if old is None:
        computed[SPLIT_COLS].to_csv(p, index=False, compression="gzip")
        return computed
    if set(old.frame_id) != set(frames.frame_id):
        raise RuntimeError(f"{site}: committed splits cover {len(old)} frames, the store has {len(frames)}; "
                           f"delete {p.name} only if the store was deliberately rebuilt")
    keep = frames.merge(old[["frame_id", "group", "partition", "round"]], on="frame_id", how="left")
    keep["official_test_kept"] = computed["official_test_kept"].iloc[0] if len(computed) else False
    keep["split_version"] = old_version
    return keep
