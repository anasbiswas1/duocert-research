"""Monte Carlo checks of the certificates on synthetic rounds (plan v2, Section 9.5): repetitions, realised rates,
power and a verdict for each certificate. One repetition draws a fresh synthetic round and one secret split. A
replay keeps one round fixed and redraws only the split, which is the randomness the guarantees are stated over.

Each certificate also runs as copies that are broken on purpose, to show that the check can see a fault.
"triage_calibration" calibrates on the checked candidates of the triage zone instead of the audit (the planted bug
of plan v2). "sure_audit" and "quiet_audit" replace the random audit draw: the audit takes the frames whose best
candidate is most confident, or least confident."""
import hashlib
import json
import zlib

import numpy as np
import pandas as pd

import certify as cf
import synth

Z_ONE_SIDED = 1.645      # one-sided 95% interval for a mean of repetitions
MC_VERSION = "1"         # bumped when a repetition changes, so cached repetitions are redrawn
COPIES = ("working", "triage_calibration", "sure_audit", "quiet_audit")
CERTIFICATES = {"pos": ("C1 positive labels", "alpha"), "cov": ("C2 frame coverage", "beta"),
                "neg": ("C3 certified negatives", "gamma")}


def protocol_from(defaults):
    """The protocol values the certificates and the synthetic rounds use, taken from config.PROTOCOL."""
    return {k: defaults[k] for k in ("tau_p", "tau_c", "tau_n", "Q", "c_min", "c_low", "alpha", "beta", "gamma",
                                     "n_audit", "triage_share", "n_check")}


def certify_round(world, protocol, rng, copy="working"):
    """One secret split of one round and all three certificates; returns the realised numbers of that split."""
    Q, n_audit = protocol["Q"], protocol["n_audit"]
    N = world["conf"].shape[0]
    slots = cf.make_slots(world["conf"], world["mask"], Q, rng)
    s = cf.slot_values(world["s"], slots, np.inf); r = cf.slot_values(world["r"], slots, np.inf)
    y = cf.slot_values(world["Y"], slots, False); w = cf.slot_values(world["W"], slots, False)
    present = slots >= 0
    if copy in ("sure_audit", "quiet_audit"):
        best = np.where(world["mask"], world["conf"], 0.0).max(1)
        order = np.argsort(-best if copy == "sure_audit" else best, kind="stable")
        rest = rng.permutation(order[n_audit:]); n_tri = int(round(protocol["triage_share"] * N))
        A, T, P = order[:n_audit], rest[:n_tri], rest[n_tri:]
    else:
        A, T, P = cf.draw_split(N, n_audit, protocol["triage_share"], rng)
    star = rng.integers(0, Q, A.size)                       # one slot drawn uniformly from each audited frame
    s_cal, y_cal, r_cal, w_cal = s[A, star], y[A, star], r[A, star], w[A, star]
    if copy == "triage_calibration":
        keep = present[T].ravel()
        st, yt, rt, wt = s[T].ravel()[keep], y[T].ravel()[keep], r[T].ravel()[keep], w[T].ravel()[keep]
        pick = np.argsort(np.abs(st - 0.5), kind="stable")[:protocol["n_check"]]      # the most uncertain candidates
        s_cal, y_cal = st[pick], yt[pick]
        pick = np.argsort(np.abs(rt - 0.5), kind="stable")[:protocol["n_check"]]
        r_cal, w_cal = rt[pick], wt[pick]
    out = {}
    m = P.size * Q
    pos, e_pos = cf.certify_positives(s[P], s_cal, y_cal, protocol["alpha"])
    wrong = ~y[P]
    out["pos_fdp"], out["pos_n"] = cf.realised(pos, wrong)
    out["pos_power"] = float((pos & y[P]).sum()) / max(int(y[P].sum()), 1)
    out["pos_share"] = out["pos_n"] / m
    out["pos_null_e"] = float(e_pos[wrong].sum()) / m       # (15): at most 1 on average
    neg, e_neg = cf.certify_negatives(r[P], r_cal, w_cal, protocol["gamma"])
    touch = w[P]; clean = present[P] & ~w[P]
    out["neg_fdp"], out["neg_n"] = cf.realised(neg, touch)
    out["neg_power"] = float((neg & clean).sum()) / max(int(clean.sum()), 1)
    out["neg_share"] = out["neg_n"] / m
    out["neg_null_e"] = float(e_neg[touch].sum()) / m
    if copy == "triage_calibration":                        # the triage zone holds no frame-level coverage labels
        out.update({"cov_fdp": np.nan, "cov_n": np.nan, "cov_power": np.nan, "cov_share": np.nan, "cov_null_p": np.nan})
    else:
        cov, p = cf.certify_coverage(world["u"][P], world["u"][A], world["Z"][A], protocol["beta"])
        z = world["Z"][P]
        out["cov_fdp"], out["cov_n"] = cf.realised(cov, z)
        out["cov_power"] = float((cov & ~z).sum()) / max(int((~z).sum()), 1)
        out["cov_share"] = out["cov_n"] / P.size
        out["cov_null_p"] = float((z & (p <= protocol["beta"])).mean())      # at most beta on average
    out["pool_frames"] = P.size
    return out


def setting_key(spec, protocol):
    """A name for the cache file that changes whenever the setting, its scenario or its protocol changes."""
    blob = json.dumps({"spec": spec, "scenario": synth.scenario(spec["scenario"]), "protocol": protocol,
                       "mc_version": MC_VERSION}, sort_keys=True, default=str)
    return f"{spec['name']}_{hashlib.sha1(blob.encode()).hexdigest()[:10]}"


def run_setting(spec, base_protocol, seed, cache_dir=None):
    """All repetitions of one setting. spec: name, scenario, copy, n_frames, reps, replay, and protocol overrides.
    Repetitions already stored under cache_dir are read back, so an interrupted run resumes at the next setting."""
    protocol = {**base_protocol, **spec.get("protocol", {})}
    key = setting_key(spec, protocol)
    path = None if cache_dir is None else cache_dir / f"{key}.csv.gz"
    if path is not None and path.exists():
        return pd.read_csv(path)
    rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
    sc = synth.scenario(spec["scenario"])
    world = synth.make_round(rng, spec["n_frames"], sc, protocol) if spec.get("replay") else None
    rows = []
    for _ in range(spec["reps"]):
        w = world if world is not None else synth.make_round(rng, spec["n_frames"], sc, protocol)
        rows.append(certify_round(w, protocol, rng, spec.get("copy", "working")))
    df = pd.DataFrame(rows)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


def verdict(mean, se, level, z=Z_ONE_SIDED):
    """Within the level, flagged, or not settled, from a one-sided interval around the mean realised rate."""
    if mean + z * se <= level:
        return "within"
    if mean - z * se > level:
        return "flagged"
    return "not settled"


def summarise(df, cert, level, n_audit):
    """Mean realised rate with its Monte Carlo error, how often and by how much single repetitions exceed the
    level, the power, and the smallest non-empty admission against its floor. null_check is a second quantity with
    a known bound: for C1 and C3 the e-values of the slots whose tested claim is true, summed and divided by the
    number of slots (Equation 15, at most 1 on average); for C2 the share of pool frames that are uncovered and
    have a p-value at or below the level (at most the level on average)."""
    f = df[f"{cert}_fdp"].to_numpy(float)
    f = f[~np.isnan(f)]
    if f.size == 0:
        return None
    mean = float(f.mean()); se = float(f.std(ddof=1) / np.sqrt(f.size)) if f.size > 1 else 0.0
    over = f > level
    share = df[f"{cert}_share"].to_numpy(float)
    admitted = share[share > 0]
    extra = (df[f"{cert}_null_e"] if f"{cert}_null_e" in df else df[f"{cert}_null_p"]).to_numpy(float)
    extra = extra[~np.isnan(extra)]
    return {"level": level, "repetitions": int(f.size), "mean_rate": round(mean, 4), "mc_error": round(se, 4),
            "low": round(mean - Z_ONE_SIDED * se, 4), "high": round(mean + Z_ONE_SIDED * se, 4),
            "verdict": verdict(mean, se, level),
            "exceed_share": round(float(over.mean()), 4),
            "exceed_mean_excess": round(float((f[over] - level).mean()), 4) if over.any() else 0.0,
            "power": round(float(df[f"{cert}_power"].mean()), 4),
            "admits_share": round(float((share > 0).mean()), 4),
            "smallest_admission": round(float(admitted.min()), 4) if admitted.size else np.nan,
            "admission_floor": round(cf.smallest_admission(n_audit, level), 4),
            "plan_floor": round(cf.smallest_admission(n_audit, level * (1.0 if cert == "cov" else cf.TILDE)), 4),
            "null_check": round(float(extra.mean()), 4) if extra.size else np.nan,
            "null_check_error": round(float(extra.std(ddof=1) / np.sqrt(extra.size)), 4) if extra.size > 1 else np.nan,
            "null_check_bound": level if cert == "cov" else 1.0}


# ----------------------------------------------------------------------------- the settings of notebook 02
def settings(reps, n_frames):
    """Working copies (every scenario, then the base scenario at other sizes and levels), replays of one fixed
    round, and broken copies."""
    names = synth.SCENARIO_NAMES
    working = [{"name": f"w_{k}", "label": names[k], "scenario": k, "copy": "working", "n_frames": n_frames,
                "reps": reps} for k in synth.SCENARIOS]
    working.append({"name": "w_base_small", "label": "Base, 400 frames", "scenario": "base", "copy": "working",
                    "n_frames": 400, "reps": reps})
    for n in (50, 200):
        working.append({"name": f"w_base_audit{n}", "label": f"Base, {n} audited frames", "scenario": "base",
                        "copy": "working", "n_frames": n_frames, "reps": reps, "protocol": {"n_audit": n}})
    for level in (0.05, 0.2):
        working.append({"name": f"w_base_level{level}", "label": f"Base, level {level}", "scenario": "base",
                        "copy": "working", "n_frames": n_frames, "reps": reps,
                        "protocol": {"alpha": level, "beta": level, "gamma": level}})
    replay = [{"name": f"r_{k}", "label": f"Replay: {names[k].lower()}", "scenario": k, "copy": "working",
               "n_frames": n_frames, "reps": reps, "replay": True} for k in ("base", "bird_like")]
    how = {"triage_calibration": "calibrated on triage", "sure_audit": "audit takes the surest frames",
           "quiet_audit": "audit takes the quietest frames"}
    broken = [{"name": f"b_{k}_{c}", "label": f"Broken: {how[c]} ({names[k].lower()})", "scenario": k, "copy": c,
               "n_frames": n_frames, "reps": reps}
              for k, c in (("bird_like", "triage_calibration"), ("base", "triage_calibration"), ("base", "sure_audit"),
                           ("bird_like", "sure_audit"), ("base", "quiet_audit"))]
    return {"working": working, "replay": replay, "broken": broken}


def run_all(specs, base_protocol, seed, cache_dir=None, log=print):
    """Runs every setting and returns one row for each setting and certificate."""
    import time
    rows = []
    for spec in specs:
        t0 = time.time()
        df = run_setting(spec, base_protocol, seed, cache_dir)
        protocol = {**base_protocol, **spec.get("protocol", {})}
        for cert, (title, level_name) in CERTIFICATES.items():
            row = summarise(df, cert, protocol[level_name], protocol["n_audit"])
            if row is not None and spec["copy"] == "triage_calibration":
                row["admission_floor"] = row["plan_floor"] = np.nan     # calibrated on checked candidates, not on the audit
            if row is not None:
                rows.append({"setting": spec["name"], "label": spec["label"], "scenario": spec["scenario"],
                             "copy": spec["copy"], "replay": bool(spec.get("replay")), "frames": spec["n_frames"],
                             "audited": protocol["n_audit"], "certificate": title, **row})
        log(f"{spec['name']}: {len(df)} repetitions, {time.time() - t0:.0f} s")
    return pd.DataFrame(rows)


def shared_z(n_rows):
    """One-sided 0.05 shared over all rows. The bounds of the null checks hold with equality in many settings, so
    an average sits on its bound and one row in twenty would pass a plain one-sided 0.05 line by chance."""
    from scipy.stats import norm
    return float(norm.ppf(1.0 - 0.05 / max(n_rows, 1)))


def failing(row, z):
    """The checks a working copy can fail on one run: the realised rate is flagged, or the null check is above its
    bound."""
    out = []
    if row["verdict"] == "flagged":
        out.append("rate")
    if row["null_check"] - z * (0.0 if pd.isna(row["null_check_error"]) else row["null_check_error"]) > row["null_check_bound"]:
        out.append("null_check")
    return out


def confirm(table, specs, base_protocol, seed, cache_dir=None):
    """A working copy that fails a check is run once more on fresh repetitions, and the failure counts only when it
    shows in both runs: at a true rate exactly on the level a single run is flagged by chance 5 times in 100."""
    by_name = {s["name"]: s for s in specs}
    z = shared_z(len(table))
    once, twice = [], []
    for _, row in table.iterrows():
        first = failing(row, z)
        if not first:
            continue
        again = {**by_name[row["setting"]], "name": row["setting"] + "_confirm"}
        df = run_setting(again, base_protocol, seed, cache_dir)
        protocol = {**base_protocol, **again.get("protocol", {})}
        cert = next(c for c, (title, _) in CERTIFICATES.items() if title == row["certificate"])
        second = summarise(df, cert, protocol[CERTIFICATES[cert][1]], protocol["n_audit"])
        record = {"setting": row["setting"], "certificate": row["certificate"], "checks": first,
                  "first": {"mean_rate": row["mean_rate"], "null_check": row["null_check"]},
                  "second": {"mean_rate": second["mean_rate"], "null_check": second["null_check"]}}
        once.append(record)
        both = [c for c in first if c in failing(second, z)]
        if both:
            twice.append({**record, "checks": both})
    return {"failed_once": once, "failed_twice": twice}


def gate(working, replay, broken, confirmation, tests_passed):
    """The check of plan v2, Section 9.5, before real data is used: the code tests pass, no working copy is above
    its level beyond Monte Carlo error, and the planted bug and at least one broken copy for each certificate are
    visibly above."""
    good = pd.concat([working, replay], ignore_index=True)
    below_floor = good[good["smallest_admission"] < good["admission_floor"] - 1e-9]
    caught = {title: sorted(broken[(broken["certificate"] == title) & (broken["verdict"] == "flagged")]["setting"])
              for title, _ in CERTIFICATES.values()}
    planted = broken[(broken["setting"] == "b_bird_like_triage_calibration") & (broken["certificate"] == CERTIFICATES["pos"][0])]
    out = {"tests_passed": bool(tests_passed),
           "working_and_replay_rows": int(len(good)),
           "verdicts": {k: int(v) for k, v in good["verdict"].value_counts().items()},
           "largest_mean_rate_over_level": float((good["mean_rate"] / good["level"]).max()),
           "largest_null_check_over_bound": float((good["null_check"] / good["null_check_bound"]).max()),
           "failed_once": confirmation["failed_once"], "failed_twice": confirmation["failed_twice"],
           "admission_below_floor": below_floor[["setting", "certificate", "smallest_admission"]].to_dict("records"),
           "broken_copies_caught": caught,
           "planted_bug_caught": bool(len(planted) and planted.iloc[0]["verdict"] == "flagged")}
    out["passed"] = bool(out["tests_passed"] and not out["failed_twice"] and not len(below_floor)
                         and all(caught.values()) and out["planted_bug_caught"])
    return out


def figure(working, replay, broken, path, level=0.1):
    """Mean realised rate of every setting at one level, with its one-sided 95% interval, for the three
    certificates. The horizontal scale is stretched below 0.2 so that the working copies can be read."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = pd.concat([working[working["level"] == level], replay, broken], ignore_index=True)
    labels = list(dict.fromkeys(rows["label"]))
    n_good = len(dict.fromkeys(rows[rows["copy"] == "working"]["label"]))
    knee, squeeze = 0.2, 0.25
    forward = lambda x: np.where(x <= knee, x, knee + (x - knee) * squeeze)
    inverse = lambda y: np.where(y <= knee, y, knee + (y - knee) / squeeze)
    blue, brick = "#2E6DA4", "#A93226"
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 0.31 * len(labels) + 1.3), sharey=True)
    for ax, (title, _) in zip(axes, CERTIFICATES.values()):
        sub = rows[rows["certificate"] == title].set_index("label")
        side = ax.get_yaxis_transform()                       # x in axes units, y in data units
        for i, lab in enumerate(labels):
            if lab not in sub.index:
                ax.text(0.995, i, "not applicable", transform=side, ha="right", va="center", fontsize=6.5,
                        color="#888888", style="italic")
                continue
            r = sub.loc[lab]; colour = brick if r["copy"] != "working" else blue
            ax.plot([max(r["low"], 0.0), r["high"]], [i, i], color=colour, lw=1.6, solid_capstyle="butt", zorder=3)
            ax.plot(r["mean_rate"], i, "o" if r["copy"] == "working" else "D", color=colour, ms=4.5, zorder=4,
                    clip_on=False)
            ax.text(0.995, i, f"{r['mean_rate']:.3f}", transform=side, ha="right", va="center", fontsize=6.5,
                    color="#333333")
        ax.axvline(level, color="#222222", lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax.axhline(n_good - 0.5, color="#999999", lw=0.6, zorder=1)
        ax.set_xscale("function", functions=(forward, inverse))
        ax.set_xlim(0, 1.3); ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.6, 1.0])
        ax.set_xticklabels(["0", "0.05", "0.1", "0.15", "0.2", "0.6", "1"], fontsize=7)
        ax.set_title(title, fontsize=9, fontweight="bold", color="#1F3864")
        ax.grid(axis="x", color="#E3E6EB", lw=0.5, zorder=0)
        for edge in ("top", "right"):
            ax.spines[edge].set_visible(False)
    axes[1].set_xlabel("Mean share of wrong units among those selected (scale compressed above 0.2; value at the right)",
                       fontsize=7.5)
    axes[0].set_yticks(range(len(labels))); axes[0].set_yticklabels(labels, fontsize=7.5)
    axes[0].set_ylim(len(labels) - 0.4, -0.6)
    handles = [Line2D([], [], color=blue, marker="o", lw=1.6, ms=4.5, label="working copy"),
               Line2D([], [], color=brick, marker="D", lw=1.6, ms=4.5, label="broken copy"),
               Line2D([], [], color="#222222", lw=0.9, ls=(0, (4, 2)), label=f"level {level}")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(path, dpi=600)
    plt.close(fig)
