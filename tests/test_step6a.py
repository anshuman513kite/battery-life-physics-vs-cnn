"""Step 6A tests: the run list, the launcher, the ablation network, the baselines' cells.

No test computes a score. One test (d) writes predictions of an UNTRAINED network
for one run into a temporary folder, to follow every file the full path opens.
"""
import builtins
import importlib.util
import json
import os
import re

import numpy as np
import pytest
import torch

from projecte.baselines import RF_TREES, NoSkill, baseline_training_windows, fit_predict, make_learner
from projecte.data import N_CURVES, Scaler, WindowDataset
from projecte.io import COMPACT, WINDOWS
from projecte.runs import CROSS_VAL_SHARE, run_specs
from projecte.train import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_DATA = os.path.exists(COMPACT) and os.path.exists(WINDOWS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="compact data not built")
SEALED = re.compile(r"b[34]c\d|_b[34]|batch ?[34]", re.IGNORECASE)

spec_ = importlib.util.spec_from_file_location("launch_step6", os.path.join(ROOT, "scripts", "launch_step6.py"))
launch = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(launch)


@pytest.fixture(scope="module")
def specs():
    return run_specs()


def by_name(specs):
    return {s["name"]: s for s in specs}


# ---------- the run list ----------

@needs_data
def test_run_counts(specs):
    exams = [s["exam"] for s in specs]
    assert len(specs) == 65
    assert exams.count("honest") == 25 and exams.count("easy") == 5
    assert exams.count("cross") == 10 and exams.count("honest_ablation") == 25
    assert len({s["name"] for s in specs}) == 65
    for s in specs:
        assert s["seed"] in range(5)          # weight seed = split seed (D9)


@needs_data
def test_cross_batch_validation_cells(specs):
    for s in specs:
        if s["exam"] != "cross":
            continue
        b_tr = s["direction"][1]
        allc = s["train_cells"] + s["val_cells"]
        assert all(f"_b{b_tr}c" in c for c in allc)
        assert len(s["val_cells"]) == int(round(CROSS_VAL_SHARE * len(allc)))
        assert all(f"_b{s['direction'][-1]}c" in c for c in s["test_cells"])


# ---------- (a) every model of a run sees the same training windows ----------

@needs_data
def test_a_baselines_use_the_networks_training_windows(specs):
    for s in specs:
        if s["exam"] == "honest_ablation":
            continue
        assert np.array_equal(baseline_training_windows(s), s["train_windows"])
        side = baseline_training_windows(s, side_check=True)
        assert np.array_equal(side, np.union1d(s["train_windows"], s["val_windows"]))
    # the ablation network trains on the same windows as the honest network
    n = by_name(specs)
    for s in specs:
        if s["exam"] == "honest_ablation":
            h = n[s["name"].replace("ablation_", "")]
            for k in ("train_windows", "val_windows", "test_windows"):
                assert np.array_equal(s[k], h[k])


@needs_data
@pytest.mark.parametrize("name", ["honest_s0_f0", "easy_s1", "cross_b2tob1_s2", "ablation_honest_s3_f4"])
def test_a_network_dataset_holds_exactly_the_spec_windows(specs, name, monkeypatch, tmp_path):
    seen = {}

    class Stop(Exception):
        pass

    def fake_train(tr, va, scaler, out_dir, **kw):
        seen.update(tr=tr.window_ids.copy(), va=va.window_ids.copy(), up=(tr.use_physics, va.use_physics),
                    scaler_cells=scaler.cells, tr_cells=tr.cells)
        raise Stop

    monkeypatch.setattr(launch, "train", fake_train)
    s = by_name(specs)[name]
    with pytest.raises(Stop):
        launch.run_one(s, str(tmp_path / name), quiet=True)
    assert np.array_equal(seen["tr"], s["train_windows"])
    assert np.array_equal(seen["tr"], baseline_training_windows(s))
    assert np.array_equal(seen["va"], s["val_windows"])
    assert seen["up"] == (s["use_physics"],) * 2
    assert seen["scaler_cells"] == seen["tr_cells"]


@needs_data
def test_a_noskill_baseline_fits_on_the_training_windows_only(specs):
    arrays = {"cap_window": np.zeros((51714, 10)), "physics": np.zeros((51714, 5)),
              "target": np.zeros(51714)}
    s = specs[0]
    arrays["target"][s["train_windows"]] = 100.0
    arrays["target"][s["val_windows"]] = 1e6        # would move the mean if it were used
    arrays["target"][s["test_windows"]] = -1e6
    te, pred, tr = fit_predict("noskill", s, arrays)
    assert np.array_equal(te, s["test_windows"]) and np.allclose(pred, 100.0)
    assert np.array_equal(tr, s["train_windows"])


def test_baseline_learners_are_the_decided_ones():
    """Ansh, 16 Nov 2026: both RF baselines = RandomForestRegressor(500 trees, random_state=split seed),
    other settings scikit-learn defaults; they differ only in their inputs."""
    from sklearn.ensemble import RandomForestRegressor
    defaults = RandomForestRegressor().get_params()
    for seed in (0, 3):
        cap, phys = make_learner("capacity", seed), make_learner("physics", seed)
        assert type(cap) is type(phys) is RandomForestRegressor
        assert cap.get_params() == phys.get_params() == dict(defaults, n_estimators=500, random_state=seed)
    assert RF_TREES == 500
    assert isinstance(make_learner("noskill", 0), NoSkill)


def test_baseline_inputs_are_nested():
    from projecte.baselines import inputs
    arrays = {"cap_window": np.arange(20.).reshape(2, 10), "physics": np.arange(10.).reshape(2, 5)}
    assert np.array_equal(inputs("capacity", arrays), arrays["cap_window"])
    assert np.array_equal(inputs("physics", arrays), arrays["physics"])


# ---------- (b) no test cell (easy: no test window) in training or validation ----------

@needs_data
def test_b_no_test_cell_in_training_or_validation(specs):
    for s in specs:
        tr, va, te = (set(s[k].tolist()) for k in ("train_windows", "val_windows", "test_windows"))
        assert not (tr & va) and not (tr & te) and not (va & te), s["name"]
        assert te, s["name"]
        if s["split_by_cell"]:
            assert not set(s["test_cells"]) & (set(s["train_cells"]) | set(s["val_cells"])), s["name"]
            assert not set(s["train_cells"]) & set(s["val_cells"]), s["name"]
        else:
            assert s["exam"] == "easy"          # the one disclosed exception (D13)


@needs_data
def test_b_honest_tests_every_cell_once_per_seed(specs):
    for seed in range(5):
        tested = [c for s in specs if s["exam"] == "honest" and s["seed"] == seed for c in s["test_cells"]]
        assert len(tested) == len(set(tested)) == 83
        wins = np.concatenate([s["test_windows"] for s in specs if s["exam"] == "honest" and s["seed"] == seed])
        assert np.array_equal(np.sort(wins), np.arange(51714))


# ---------- (c) the ablation network receives no physics numbers ----------

def toy(n, use_physics):
    rng = np.random.default_rng(0)
    return WindowDataset(rng.normal(0, 0.01, (20, 1000)), rng.integers(0, 20, (n, N_CURVES)),
                         1 + rng.normal(0, 0.03, (n, N_CURVES)), rng.normal(0, 1, (n, 5)),
                         rng.uniform(0, 900, n), ["a"], use_physics=use_physics)


def test_c_ablation_receives_no_physics_numbers():
    ds = toy(30, use_physics=False)
    sc = Scaler.fit(ds)
    ds.set_scaler(sc)
    x, e, y = ds[torch.arange(30)]
    assert e.shape == (30, N_CURVES)
    assert torch.allclose(e, (ds.cap - sc.t("cap_mean")) / sc.t("cap_std"))
    ds.physics = ds.physics * 100 + 7            # changing the physics numbers changes nothing
    assert torch.equal(ds[torch.arange(30)][1], e)
    m = build_model(use_physics=False)
    assert m.head[0].in_features == 32 * 4 + N_CURVES
    assert m(x, e).shape == (30,)
    assert build_model(use_physics=True).head[0].in_features == 32 * 4 + N_CURVES + 5


def test_c_train_refuses_mismatched_ablation(tmp_path):
    from projecte.train import train
    a, b = toy(40, False), toy(40, True)
    b.cells, b.window_ids = ("b",), np.arange(100, 140)
    with pytest.raises(AssertionError):
        train(a, b, Scaler.fit(a), str(tmp_path), use_physics=False, max_epochs=1, quiet=True)


@needs_data
def test_c_every_ablation_run_is_physics_free(specs):
    for s in specs:
        assert s["use_physics"] == (s["exam"] != "honest_ablation")


# ---------- (d) no file from batches 3 or 4 is read ----------

@needs_data
def test_d_no_sealed_file_is_opened(monkeypatch, tmp_path):
    opened = []
    real_open, real_listdir = builtins.open, os.listdir

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)

    def spy_listdir(p="."):
        out = real_listdir(p)
        opened.extend(os.path.join(str(p), x) for x in out if SEALED.search(x))
        return out

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(os, "listdir", spy_listdir)

    def fake_train(tr, va, scaler, out_dir, use_physics=True, **kw):   # skip the training itself
        torch.save({"model": build_model(use_physics).state_dict()}, os.path.join(out_dir, "best.pt"))
        return {"history": [], "best_epoch": 0, "best_val": float("nan"), "stopped": "test", "n_parameters": 0}

    monkeypatch.setattr(launch, "train", fake_train)
    specs = run_specs()
    s = by_name(specs)["cross_b1tob2_s0"]
    out = tmp_path / s["name"]
    launch.run_one(s, str(out), quiet=True)
    from projecte.baselines import load_baseline_arrays
    load_baseline_arrays()
    assert opened, "the spy saw no file"
    bad = [p for p in opened if SEALED.search(os.path.basename(p))]
    assert not bad, bad
    with np.load(out / "preds_test.npz") as z:     # predictions only: no target, no score
        assert set(z.files) == {"window_ids", "pred_cycles"}
        assert np.array_equal(z["window_ids"], s["test_windows"])


# ---------- (e) the launcher skips a finished run and redoes an unfinished one ----------

def test_e_launcher_skips_finished_runs(tmp_path):
    specs = [{"name": n, "train_windows": [0], "val_windows": [1]} for n in ("r1", "r2", "r3")]
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "done.json").write_text("{}")
    (tmp_path / "r2").mkdir()
    (tmp_path / "r2" / "last.pt").write_text("interrupted")      # interrupted: no done.json
    called = []

    def fake(spec, out):
        called.append(spec["name"])
        with open(os.path.join(out if os.path.isdir(out) else (os.makedirs(out) or out), "done.json"), "w") as fh:
            fh.write("{}")

    ran = launch.run_all(specs, runs_dir=str(tmp_path), run_fn=fake, threads=1)
    assert called == ran == ["r2", "r3"]
    prog = json.loads((tmp_path / "progress.json").read_text())
    assert prog["done"] == prog["total"] == 3 and prog["last_finished"] == "r3" and prog["threads"] == 1
    called.clear()
    assert launch.run_all(specs, runs_dir=str(tmp_path), run_fn=fake, threads=1) == [] and called == []
