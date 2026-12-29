"""CPU tests of the audit replay (experiment plan, Sections 4.4, 4.5 and 4.8): a working redraw equals the scorer
module's split, the verdict rule, and every broken copy and ablation runs; the broken copies admit more errors than
the working copy on a hard synthetic round (triage calibration).
Run: python -m pytest -q tests/test_replay.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as rp  # noqa: E402
import rounds as rd  # noqa: E402
import scorers as sc  # noqa: E402
from test_rounds import PROT, synthetic_round  # noqa: E402


@pytest.fixture(scope="module")
def world():
    ids, gts, cands, u = synthetic_round(n=500, seed=3)
    w, X = rd.world_from(ids, gts, cands, u, PROT)
    return w, X


def test_working_draw_equals_scorer_split(world):
    w, X = world
    got = rp.draw(w, X, PROT, np.random.default_rng([11, 2]), 31)
    ref = sc.run_split({k: w[k] for k in ("conf", "mask", "Y", "W", "u", "Z")}, X, PROT, np.random.default_rng([11, 2]), 31)
    for c in ("c1", "c2", "c3"):
        assert got[f"{c}_n"] == ref[f"{c}_n"] and got[f"{c}_fdp"] == pytest.approx(ref[f"{c}_fdp"])


def test_verdict_rule():
    assert rp.verdict(np.full(100, 0.05) + np.linspace(-0.01, 0.01, 100), 0.1)["verdict"] == "within"
    assert rp.verdict(np.full(100, 0.3) + np.linspace(-0.01, 0.01, 100), 0.1)["verdict"] == "flagged"
    v = rp.verdict(np.array([0.0, 0.2] * 5), 0.1)
    assert v["verdict"] == "not settled" and v["share_draws_above"] == pytest.approx(0.5)


def test_every_copy_runs_and_summarises(world):
    w, X = world
    for copy in rp.COPIES:
        t = rp.replay(w, X, PROT, 4, 5, copy)
        assert len(t) == 4 and {"c1_fdp", "c2_fdp", "c3_fdp"} <= set(t.columns)
        s = rp.summarise(t, PROT, {"copy": copy})
        assert set(s.certificate) == {"c1", "c2", "c3"}
    t = rp.replay(w, X, PROT, 3, 5, "working", certs=("c1",))
    assert "c2_fdp" not in t and len(rp.summarise(t, PROT, {})) == 1


def test_broken_copies_admit_more_errors(world):
    w, X = world
    hard = dict(w)
    keep = np.clip(1.6 * w["conf"] - 0.6, 0, 1)                    # errors concentrate on low-confidence boxes
    hard["Y"] = w["Y"] & (np.random.default_rng(0).random(w["Y"].shape) < keep)
    work = rp.replay(hard, X, PROT, 30, 9, "working", certs=("c1",)).c1_fdp.mean()
    leak = rp.replay(hard, X, PROT, 30, 9, "triage_calibration", certs=("c1",)).c1_fdp.mean()
    assert work <= 0.1 + 0.05
    assert leak > 0.1 + 0.05 and leak > work


def test_ablation_list_runs(world, tmp_path):
    w, X = world
    rows = []
    for name, copy, change in rp.ABLATIONS:
        prot = dict(PROT, **change)
        ww, XX = (rd.world_from(*synthetic_round(n=500, seed=3), prot) if {"Q", "tau_p"} & set(change) else (w, X))
        t = rp.replay(ww, XX, prot, 2, 5, copy)
        rows.append(rp.summarise(t, prot, {"world": "w", "ablation": name}))
    table = pd.concat(rows, ignore_index=True)
    assert set(table.ablation) == {a[0] for a in rp.ABLATIONS}
    assert table.loc[table.ablation == "level_0.05", "level"].eq(0.05).all()
    rp.fig_ablations(table, tmp_path / "a.png", {"w": "World"}, [a[0] for a in rp.ABLATIONS], {a[0]: a[0] for a in rp.ABLATIONS})
    assert (tmp_path / "a.png").stat().st_size > 10000


def test_parallel_redraws_equal_one_process():
    ids, gts, cands, u = synthetic_round(n=600, seed=9)
    world, X = rd.world_from(ids, gts, cands, u, dict(PROT, Q=3))
    one = rp.replay(world, X, PROT, 24, 5, n_workers=1)
    many = rp.replay(world, X, PROT, 24, 5, n_workers=2)
    pd.testing.assert_frame_equal(one, many)


def test_parallel_redraws_work_when_main_is_a_notebook(tmp_path, monkeypatch):
    main = sys.modules["__main__"]
    nb = tmp_path / "notebook.ipynb"
    nb.write_text('{"cells": [], "metadata": {"x": null}}')
    monkeypatch.setattr(main, "__file__", str(nb), raising=False)
    monkeypatch.setattr(main, "__spec__", None, raising=False)
    ids, gts, cands, u = synthetic_round(n=400, seed=2)
    world, X = rd.world_from(ids, gts, cands, u, dict(PROT, Q=3))
    out = rp.replay(world, X, PROT, 20, 3, n_workers=2)
    assert len(out) == 20 and main.__file__ == str(nb)
