"""Federated rounds over the built sites (plan v2, Section 6.9; federated run design v2, 31 December 2026).

Sites S1, S4 and S5 train one detector by federated averaging. S4 and S5 are videos stored at 5 frames per second; this
run keeps one frame per second of every recording (every fifth stored frame in frame order), so that neighbouring
frames are not near copies and the three sites hold similar shares of the training data. S1 is a set of images and is
used as it is. Every site computes its own certificates from its own audit with the round's shared model: C1 at every
site, C2 and C3 only at S1, the one site whose labels are complete (notebook 00).

The training list of a site and round (design, Equation 1) holds every frame a person labelled (seed frames and the
frames labelled within the method's human budget) and fills the rest of the cap at random with machine-labelled frames
that are not fully ignored. A frame whose label is only one ignore box over the whole frame teaches nothing.

The pooled calibration (design, Section 6) pools the three sites' audits into one calibration set and runs one e-BH step
over the three pools; it is what a single calibration on the server would give, and is compared with each site's own
certificate in the same redraw."""
from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import certify as cf
import rounds
import scorers as sc

SITE_INDEX = {"S1": 0, "S4": 1, "S5": 2}
ONE_FPS_SITES = ("S4", "S5")
FPS_STEP = 5                                   # stored at 5 frames per second; one in five gives one per second
CERTS = {"S1": ("c1", "c2", "c3"), "S4": ("c1",), "S5": ("c1",)}
SITE_NAMES = {"S1": "S1 DUT Anti-UAV", "S4": "S4 Anti-UAV (visible)", "S5": "S5 Anti-UAV410 (thermal)"}


# ----------------------------------------------------------------------------- frames at the federated rate
def frame_index(frame_ids: pd.Series) -> pd.Series:
    return frame_ids.str.rsplit("/", n=1).str[-1].astype(int)


def one_fps(splits: pd.DataFrame, step: int = FPS_STEP) -> pd.DataFrame:
    """Every step-th stored frame of each recording, counted in frame order from the first; every recording keeps its
    first frame, and partitions are unchanged because a recording never crosses partitions."""
    t = splits.assign(_i=frame_index(splits.frame_id)).sort_values(["recording", "_i"], kind="stable")
    keep = t[t.groupby("recording").cumcount().to_numpy() % step == 0]
    return keep.drop(columns="_i").sort_values("frame_id", kind="stable").reset_index(drop=True)


def site_frames(site: str, rate_sites=ONE_FPS_SITES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The site's frame table (with partition and round) and box table at the federated rate."""
    import config
    import store
    fr, bx = store.load(site)
    sp = pd.read_csv(config.REPORTS / f"00_splits_{site}.csv.gz", dtype={"official_split": object})
    if site in rate_sites:
        sp = one_fps(sp)
    fr = fr.merge(sp[["frame_id", "partition", "round"]], on="frame_id", how="inner")
    return fr.reset_index(drop=True), bx[bx.frame_id.isin(set(fr.frame_id))].reset_index(drop=True)


def frame_card(site: str, fr: pd.DataFrame, bx: pd.DataFrame) -> pd.DataFrame:
    import config
    drones = bx[bx.cls == config.DRONE].groupby("frame_id").size()
    t = fr.assign(drones=fr.frame_id.map(drones).fillna(0).astype(int))
    g = t.groupby(["partition", "round"]).agg(frames=("frame_id", "size"), recordings=("recording", "nunique"),
                                              drones=("drones", "sum")).reset_index()
    return g.assign(site=site)[["site", "partition", "round", "frames", "recordings", "drones"]]


# ----------------------------------------------------------------------------- random generators (frozen in 14_protocol.json)
def split_rng(seed: int, k: int, site: str, r: int):
    return np.random.default_rng([seed + 23, k, SITE_INDEX[site], r])


def fit_seed(seed: int, k: int, site: str, r: int) -> int:
    return seed + 23 + 10 * k + 100 * SITE_INDEX[site] + 1000 * (r - 2)


def b1_rng(seed: int, k: int, site: str, r: int):
    return np.random.default_rng([seed + 29, k, SITE_INDEX[site], r])


def sample_rng(seed: int, k: int, site: str, r: int):
    return np.random.default_rng([seed + 31, k, SITE_INDEX[site], r])


def local_seed(k: int, r: int, step: int, site: str) -> int:
    return 1000 * k + 100 * r + 10 * step + SITE_INDEX[site]


# ----------------------------------------------------------------------------- certificates at one site
def certify_site(world: dict, X: np.ndarray, prot: dict, rng, fit: int, costs: dict, certs=("c1", "c2", "c3")) -> dict:
    """rounds.certify_round with the certificates a site may run: at a site whose labels are not complete, C2 and C3
    admit nothing and their statistics are empty. The random calls are those of certify_round, so a site's split is the
    same whichever certificates run."""
    res = rounds.certify_round(world, X, prot, rng, fit, costs)
    if "c3" not in certs:
        res["neg"] = np.zeros_like(res["neg"])
        res["stats"].update({"c3_fdp": np.nan, "c3_n": 0, "c3_share": np.nan, "c3_power": np.nan})
    if "c2" not in certs:
        res["cov"] = np.zeros_like(res["cov"])
        res["stats"].update({"c2_fdp": np.nan, "c2_n": 0, "c2_share": np.nan, "c2_power": np.nan})
    return res


# ----------------------------------------------------------------------------- the training list (design, Equation 1)
def fully_ignored(rs: list, full: bool) -> bool:
    """A frame whose label is only one ignore box over the whole frame: no positive, no negative, no background."""
    return bool(full) and not any(c in (rounds.CLS_POS, rounds.CLS_NEG) for c, _ in rs)


def split_written(paths: list, rows: dict, full, human: set) -> tuple[list, list, int]:
    """rounds.write_round returns paths in sorted frame order; this splits them into frames a person labelled and
    machine-labelled frames that are not fully ignored, and counts the fully ignored ones."""
    order = sorted(rows)
    assert len(order) == len(paths)
    hum, mac, ign = [], [], 0
    for i, p in zip(order, paths):
        if i in human:
            hum.append(p)
        elif fully_ignored(rows[i], bool(full[i]) if full is not None else False):
            ign += 1
        else:
            mac.append(p)
    return hum, mac, ign


def training_list(human: list, machine: list, cap: int, rng) -> list:
    """Every human-labelled frame, then machine-labelled frames drawn at random up to cap. If the human frames alone
    exceed cap (R2, where every frame is labelled), cap of them are drawn at random."""
    human = sorted(str(p) for p in human)
    machine = sorted(str(p) for p in machine)
    if len(set(human) & set(machine)):
        raise ValueError("a frame cannot be both human- and machine-labelled")
    if len(human) >= cap:
        return sorted(np.asarray(human)[rng.choice(len(human), cap, replace=False)].tolist())
    room = cap - len(human)
    if len(machine) > room:
        machine = np.asarray(machine)[rng.choice(len(machine), room, replace=False)].tolist()
    return sorted(human + list(machine))


# ----------------------------------------------------------------------------- labels kept on Drive (a run resumes in a new session)
def label_records(ids: list, meta: pd.DataFrame, rows: dict, full, human: set) -> pd.DataFrame:
    """One record per frame a method trains on in a round: its YOLO label text (rounds.yolo_text) and whether a person
    labelled it, a machine labelled it, or it is fully ignored (left out of training)."""
    m = meta.set_index("frame_id")
    out = []
    for i, rs in sorted(rows.items()):
        f = ids[i]
        fl = bool(full[i]) if full is not None else False
        kind = "human" if i in human else ("ignored" if fully_ignored(rs, fl) else "machine")
        out.append({"frame_id": f, "ext": m.loc[f, "ext"], "kind": kind,
                    "text": rounds.yolo_text(rs, fl, int(m.loc[f, "width"]), int(m.loc[f, "height"]))})
    return pd.DataFrame(out, columns=["frame_id", "ext", "kind", "text"])


def materialise(out_dir, records: pd.DataFrame, image_dir) -> tuple[list, list]:
    """Writes a round's label files and image links into a method's training folder on the runtime disk; returns the
    image paths of the human-labelled and of the machine-labelled frames. Fully ignored frames are not written."""
    import yolo_io
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    hum, mac = [], []
    for r in records.itertuples(index=False):
        if r.kind == "ignored":
            continue
        stem = yolo_io.file_stem(r.frame_id)
        img = out_dir / "images" / f"{stem}{r.ext}"
        if not img.is_symlink() and not img.exists():
            img.symlink_to(Path(image_dir) / f"{stem}{r.ext}")
        (out_dir / "labels" / f"{stem}.txt").write_text(r.text)
        (hum if r.kind == "human" else mac).append(img)
    return hum, mac


def empty_candidates() -> pd.DataFrame:
    import candidates as cd
    return pd.DataFrame({c: pd.Series(dtype=float) for c in ["x1", "y1", "x2", "y2", "conf"] + cd.FEATURES}).assign(
        frame_id=pd.Series(dtype=object))


# ----------------------------------------------------------------------------- one site's scores in one redraw
def site_scores(world: dict, X: np.ndarray, prot: dict, rng, fit: int) -> dict:
    """The steps of replay.draw (working copy) up to the C1 inputs: split, triage, scorers, slots and the audited slot
    of each audited frame, in the same order of random calls."""
    N, C = world["conf"].shape
    Q = prot["Q"]
    A, T, P = cf.draw_split(N, prot["n_audit"], prot["triage_share"], rng)
    tri = np.zeros((N, C), bool); tri[T] = True
    tri &= world["mask"]
    ti, tj = np.nonzero(tri)
    pick = sc.most_uncertain(world["conf"][ti, tj], prot["n_check"], rng)
    ti, tj = ti[pick], tj[pick]
    dec = sc.operator(world["Y"][ti, tj], world["W"][ti, tj])
    Xtr = X[ti, tj]
    q_cor = sc.fit(Xtr, dec == 2, fit)                 # C1 needs only the correctness scorer; fitting draws no random numbers
    live = world["mask"]
    s = np.full((N, C), np.inf)
    s[live] = 1.0 - q_cor.predict_proba(X[live])[:, 1]
    slots = cf.make_slots(world["conf"], world["mask"], Q, rng)
    sv = cf.slot_values(s, slots, np.inf)
    yv = cf.slot_values(world["Y"], slots, False)
    star = rng.integers(0, Q, A.size)
    return {"s_pool": sv[P], "s_cal": sv[A, star], "y_cal": yv[A, star], "y_pool": yv[P], "pool_frames": P.size}


def pooled_draw(worlds: list, Xs: list, prot: dict, seed: int, k: int) -> list[dict]:
    """One redraw at every site: each site's own C1, and one C1 calibrated on the pooled audits of all sites and
    selected over the pooled pools. Returns one row per site with both realised errors."""
    parts = [site_scores(w, X, prot, np.random.default_rng([seed, k, j]), seed + 10 * k + 100000 * j)
             for j, (w, X) in enumerate(zip(worlds, Xs))]
    pooled, _ = cf.certify_positives(np.concatenate([p["s_pool"] for p in parts]), np.concatenate([p["s_cal"] for p in parts]),
                                     np.concatenate([p["y_cal"] for p in parts]), prot["alpha"])
    rows, start = [], 0
    for j, p in enumerate(parts):
        own, _ = cf.certify_positives(p["s_pool"], p["s_cal"], p["y_cal"], prot["alpha"])
        mine = pooled[start:start + p["pool_frames"]]
        start += p["pool_frames"]
        f_own, n_own = cf.realised(own, ~p["y_pool"])
        f_pool, n_pool = cf.realised(mine, ~p["y_pool"])
        good = max(int(p["y_pool"].sum()), 1)
        rows.append({"draw": k, "site_index": j, "own_fdp": f_own, "own_n": n_own, "own_power": float((own & p["y_pool"]).sum()) / good,
                     "pooled_fdp": f_pool, "pooled_n": n_pool, "pooled_power": float((mine & p["y_pool"]).sum()) / good})
    allw = np.concatenate([~p["y_pool"] for p in parts])
    f_all, n_all = cf.realised(pooled, allw)
    for r in rows:
        r.update({"pooled_fdp_all_sites": f_all, "pooled_n_all_sites": n_all})
    return rows


_JOB = {}


def _init(worlds, Xs, prot, seed):
    _JOB.update(worlds=worlds, Xs=Xs, prot=prot, seed=seed)


def _draws(ks):
    return [row for k in ks for row in pooled_draw(_JOB["worlds"], _JOB["Xs"], _JOB["prot"], _JOB["seed"], int(k))]


def replay_pooled(worlds: list, Xs: list, prot: dict, R: int, seed: int, n_workers: int | None = None) -> pd.DataFrame:
    """R pooled redraws, shared out over worker processes as in replay.replay; the rows do not depend on the split."""
    import replay
    n = replay.workers() if n_workers is None else max(1, n_workers)
    n = min(n, max(1, R // 10))
    if n == 1:
        _init(worlds, Xs, prot, seed)
        return pd.DataFrame(_draws(range(R)))
    chunks = [list(c) for c in np.array_split(np.arange(R), 4 * n) if len(c)]
    with replay._hidden_main(), ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_init,
                                                    initargs=(worlds, Xs, prot, seed)) as ex:
        rows = [row for part in ex.map(_draws, chunks) for row in part]
    return pd.DataFrame(rows)


def summarise_pooled(draws: pd.DataFrame, sites: list, level: float) -> pd.DataFrame:
    import replay
    out = []
    for j, s in enumerate(sites):
        t = draws[draws.site_index == j]
        for name in ("own", "pooled"):
            v = replay.verdict(t[f"{name}_fdp"], level)
            out.append({"site": s, "calibration": "this site's audit" if name == "own" else "pooled audits", "level": level, **v,
                        "mean_admitted": float(t[f"{name}_n"].mean()), "mean_power": float(t[f"{name}_power"].mean())})
    t = draws[draws.site_index == 0]
    v = replay.verdict(t["pooled_fdp_all_sites"], level)
    out.append({"site": "all sites", "calibration": "pooled audits", "level": level, **v,
                "mean_admitted": float(t["pooled_n_all_sites"].mean()), "mean_power": np.nan})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- detection measures
def recall_at_false_rate(p: pd.DataFrame, g: pd.DataFrame, n_frames: int, rate: float = 0.01) -> float:
    """Recall at the highest score threshold below which false boxes reach rate per frame (one false box per 100 frames
    at the default). p carries tp from evaluate.match_all."""
    if len(g) == 0:
        return float("nan")
    q = p.sort_values("conf", ascending=False, kind="stable")
    fp = np.cumsum(~q.tp.to_numpy(bool))
    tp = np.cumsum(q.tp.to_numpy(bool))
    ok = fp <= rate * n_frames
    return float(tp[ok].max() / len(g)) if ok.any() else 0.0


def false_boxes_per_1000(p: pd.DataFrame, n_frames: int, conf: float = 0.5) -> float:
    """Boxes at score conf or more that match no drone, per 1,000 frames (as notebooks 06 and 12)."""
    return 1000.0 * int(((p.conf >= conf) & ~p.tp).sum()) / max(n_frames, 1)


# ----------------------------------------------------------------------------- figure (600 dpi)
def fig_validity(validity: pd.DataFrame, pooled: pd.DataFrame, path, level: float = 0.1):
    """Mean realised error with its one-sided 95% bound, by site: C1 working copy, the broken copy, each stress, and
    the pooled calibration beside each site's own."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sites = list(dict.fromkeys(validity.site))
    rows = [("working", "c1", "Working copy (C1)", "#2E6DA4"), ("fog", "c1", "Fog", "#6B6B6B"),
            ("low_light", "c1", "Low light", "#4D4D4D"), ("planted", "c1", "Bird-like drones planted", "#1B7837"),
            ("confident_audit", "c1", "Broken copy: surest frames audited", "#A93226")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.5, 1.1]})
    ax = axes[0]
    w = 0.15
    for i, (cond, cert, name, colour) in enumerate(rows):
        t = validity[(validity.condition == cond) & (validity.certificate == cert)].set_index("site")
        x = np.arange(len(sites)) + (i - 2) * w
        m = [t.loc[s, "mean"] if s in t.index else np.nan for s in sites]
        u = [t.loc[s, "upper"] if s in t.index else np.nan for s in sites]
        ax.bar(x, m, w * 0.9, color=colour, label=name)
        ax.errorbar(x, m, yerr=[np.zeros(len(m)), np.array(u) - np.array(m)], fmt="none", ecolor="black", lw=0.7, capsize=1.5)
    ax.axhline(level, color="black", lw=0.8, ls="--")
    ax.text(len(sites) - 0.5, level, " level", va="bottom", ha="right", fontsize=7)
    ax.set_xticks(np.arange(len(sites)))
    ax.set_xticklabels([SITE_NAMES.get(s, s).replace(" (", "\n(") for s in sites], fontsize=7)
    ax.set_ylabel("Share of wrong admitted boxes (mean)", fontsize=8)
    ax.set_title("(a) C1 at each site, round 2", fontsize=8.5, loc="left")
    ax.legend(fontsize=6.3, frameon=False, loc="upper left")
    ax.tick_params(labelsize=7)
    ax2 = axes[1]
    for i, (cal, colour) in enumerate((("this site's audit", "#2E6DA4"), ("pooled audits", "#D98C1F"))):
        t = pooled[(pooled.calibration == cal) & (pooled.site != "all sites")].set_index("site")
        x = np.arange(len(sites)) + (i - 0.5) * 0.36
        m = [t.loc[s, "mean"] for s in sites]
        u = [t.loc[s, "upper"] for s in sites]
        ax2.bar(x, m, 0.33, color=colour, label="Each site's own audit" if i == 0 else "One pooled calibration")
        ax2.errorbar(x, m, yerr=[np.zeros(len(m)), np.array(u) - np.array(m)], fmt="none", ecolor="black", lw=0.7, capsize=1.5)
    ax2.axhline(level, color="black", lw=0.8, ls="--")
    ax2.set_xticks(np.arange(len(sites)))
    ax2.set_xticklabels(sites, fontsize=7)
    ax2.set_title("(b) Own audit or one pooled calibration", fontsize=8.5, loc="left")
    ax2.legend(fontsize=6.3, frameon=False, loc="upper left")
    ax2.tick_params(labelsize=7)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.set_ylim(bottom=0)
    top = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(0, max(top, level * 1.6))
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, facecolor="white")
    plt.close(fig)
