"""Synthetic rounds with known labels, for testing the certificate code (plan v2, notebook 02). A round is a set of
frames with ground-truth drones, candidate boxes with confidences and scores, and the labels of Equations (1) to (3)
computed from the geometry. Nothing here models a real detector. The scenarios cover the cases the certificate code
must handle: clustered candidates, ties, empty slots, uncovered drones, confident wrong boxes, and rounds in which
every claim under test is true."""
import numpy as np

import certify as cf

FRAME_W, FRAME_H = 1280, 720
D_MAX = 3            # ground-truth columns per frame
F_MAX = 4            # false-positive columns per frame
# candidate columns: one box on each detected drone, up to two duplicates of it, then the false positives
N_CAND = 3 * D_MAX + F_MAX

BASE = {
    "p_drones": (0.15, 0.70, 0.12, 0.03),   # share of frames with 0, 1, 2, 3 drones
    "size": 24.0,                           # median drone side in pixels
    "p_det": 0.85,                          # chance that a medium drone gets a box; smaller drones get fewer
    "p_dup1": 0.10, "p_dup2": 0.0,          # chance of a duplicate box on a detected drone, and of a second one
    "fp_rate": 1.50,                        # mean number of boxes on clutter per frame
    "hit_conf": (6.0, 2.0), "dup_conf": (2.0, 3.0), "fp_conf": (1.2, 6.0),   # Beta laws of the confidences
    "jitter": 0.12,                         # localisation noise of a box, as a share of the drone's side
    "score_noise": 0.08,                    # noise of the two scorers around the confidence
    "decimals": None,                       # scores rounded to this many decimals (None keeps them continuous)
    "p_weak_miss": 0.60, "p_weak_bg": 0.25, # chance of a response under the floor on a missed drone, and on clutter
    "force_miss": False,                    # every frame holds a drone that gets no box
}
SCENARIOS = {
    "base": {},
    "clustered": {"p_dup1": 0.70, "p_dup2": 0.50, "dup_conf": (5.0, 2.0), "fp_rate": 0.30},
    "ties": {"decimals": 1},
    "empty_slots": {"p_drones": (0.70, 0.28, 0.02, 0.0), "fp_rate": 0.05, "p_dup1": 0.02},
    "uncovered": {"p_det": 0.45, "size": 14.0, "p_weak_miss": 0.50},
    "bird_like": {"fp_rate": 1.20, "fp_conf": (5.0, 2.0)},
    "faint_drones": {"hit_conf": (1.6, 4.0), "dup_conf": (1.2, 5.0), "p_dup1": 0.30, "fp_rate": 1.00},
    "no_drones": {"p_drones": (1.0, 0.0, 0.0, 0.0), "fp_rate": 1.00, "fp_conf": (3.0, 2.0)},
    "all_uncovered": {"p_drones": (0.0, 0.80, 0.17, 0.03), "force_miss": True},
}
SCENARIO_NAMES = {
    "base": "Base", "clustered": "Clustered candidates", "ties": "Tied scores", "empty_slots": "Mostly empty slots",
    "uncovered": "Many uncovered drones", "bird_like": "Confident wrong boxes", "faint_drones": "Low-confidence drones",
    "no_drones": "No drone anywhere", "all_uncovered": "Every frame uncovered",
}


def scenario(name):
    return {**BASE, **SCENARIOS[name]}


def make_round(rng, n_frames, sc, protocol):
    """One synthetic round: boxes, confidences, scores s, r and u, and the labels Y, W and Z."""
    N, D, F = n_frames, D_MAX, F_MAX
    c_min, c_low = protocol["c_min"], protocol["c_low"]
    n_drones = rng.choice(4, size=N, p=sc["p_drones"])
    gt_mask = np.arange(D)[None, :] < n_drones[:, None]
    side = np.clip(np.exp(rng.normal(np.log(sc["size"]), 0.6, (N, D))), 6.0, 160.0)
    height = side * rng.uniform(0.6, 1.1, (N, D))
    cx = rng.uniform(100, FRAME_W - 100, (N, D)); cy = rng.uniform(60, FRAME_H - 60, (N, D))
    gt = np.stack([cx - side / 2, cy - height / 2, cx + side / 2, cy + height / 2], -1)
    detected = gt_mask & (rng.random((N, D)) < sc["p_det"] * np.clip(np.sqrt(side / 16.0), 0.4, 1.0))
    if sc["force_miss"]:
        detected[:, 0] = False

    def near(scale):                                   # a box near each drone, shifted and resized at random
        dx = rng.normal(0, scale, (N, D)) * side; dy = rng.normal(0, scale, (N, D)) * height
        w = side * np.exp(rng.normal(0, scale, (N, D))); h = height * np.exp(rng.normal(0, scale, (N, D)))
        return np.stack([cx + dx - w / 2, cy + dy - h / 2, cx + dx + w / 2, cy + dy + h / 2], -1)

    dup1 = detected & (rng.random((N, D)) < sc["p_dup1"])
    dup2 = dup1 & (rng.random((N, D)) < sc["p_dup2"])
    n_fp = np.minimum(rng.poisson(sc["fp_rate"], N), F)
    fp_mask = np.arange(F)[None, :] < n_fp[:, None]
    fside = np.clip(np.exp(rng.normal(np.log(sc["size"]), 0.6, (N, F))), 6.0, 160.0)
    fheight = fside * rng.uniform(0.6, 1.1, (N, F))
    fx = rng.uniform(100, FRAME_W - 100, (N, F)); fy = rng.uniform(60, FRAME_H - 60, (N, F))
    fp_box = np.stack([fx - fside / 2, fy - fheight / 2, fx + fside / 2, fy + fheight / 2], -1)
    cand = np.concatenate([near(sc["jitter"]), near(1.5 * sc["jitter"]), near(1.5 * sc["jitter"]), fp_box], axis=1)
    conf = np.concatenate([rng.beta(*sc["hit_conf"], (N, D)), rng.beta(*sc["dup_conf"], (N, D)),
                           rng.beta(*sc["dup_conf"], (N, D)), rng.beta(*sc["fp_conf"], (N, F))], axis=1)
    fired = np.concatenate([detected, dup1, dup2, fp_mask], axis=1)
    mask = fired & (conf >= c_min)                     # the detector's floor: weaker responses are not candidates
    # coverage score (11): the strongest response under the floor, 0 when there is none
    under = np.where(fired & (conf < c_min) & (conf >= c_low), conf, 0.0).max(1)
    missed = gt_mask & ~detected
    on_missed = np.where(missed & (rng.random((N, D)) < sc["p_weak_miss"]), rng.uniform(c_low, c_min, (N, D)), 0.0).max(1)
    on_clutter = np.where(rng.random(N) < sc["p_weak_bg"], rng.uniform(c_low, c_min, N), 0.0)
    u = np.maximum(np.maximum(under, on_missed), on_clutter)
    # the two scorers of (10): low s means "probably a correct box", low r means "probably touches no drone"
    s = 1.0 - np.clip(conf + rng.normal(0, sc["score_noise"], conf.shape), 0.001, 0.999)
    r = np.clip(conf + rng.normal(0, sc["score_noise"], conf.shape), 0.001, 0.999)
    if sc["decimals"] is not None:
        s = np.round(s, sc["decimals"]); r = np.round(r, sc["decimals"]); u = np.round(u, sc["decimals"] + 1)
    iou = cf.iou_matrix(cand, gt)
    return {"cand": cand, "conf": conf, "mask": mask, "gt": gt, "gt_mask": gt_mask, "s": s, "r": r, "u": u,
            "Y": cf.label_correct(iou, conf, mask, gt_mask, protocol["tau_p"]),
            "W": cf.label_touch(iou, mask, gt_mask, protocol["tau_n"]),
            "Z": cf.frame_uncovered(iou, mask, gt_mask, protocol["tau_c"])}
