"""Step 5B tests: the Dataset, the scaler, the network and the training loop.

No test here loads a test cell of the fold it uses, and none computes a score.
"""
import inspect
import os

import numpy as np
import pytest
import torch

import projecte.data as data_mod
import projecte.model as model_mod
import projecte.train as train_mod
from projecte.data import COMPACT_KEYS, N_CURVES, N_EXTRA, WINDOW_KEYS, Scaler, WindowDataset, honest_cells
from projecte.io import COMPACT, WINDOWS, SealedBatchError
from projecte.model import CurveCNN, count_parameters
from projecte.splits import N_FOLDS, SEEDS
from projecte.train import train
from projecte.windows import MODEL_INPUT_KEYS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_DATA = os.path.exists(COMPACT) and os.path.exists(WINDOWS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="compact data not built")


def toy(n_windows, cells, seed, shift=0.0, n_rows=40, n_marks=1000):
    """A small made-up dataset; the target depends on the inputs so it can be learned."""
    rng = np.random.default_rng(seed)
    curves = rng.normal(shift, 0.02, (n_rows, n_marks)).cumsum(axis=1) / 30
    rows = rng.integers(0, n_rows, (n_windows, N_CURVES))
    cap = 1.0 + shift + rng.normal(0, 0.03, (n_windows, N_CURVES))
    physics = rng.normal(shift, 1.0, (n_windows, 5))
    target = 500 + 300 * physics[:, 0] + 2000 * (cap[:, 0] - 1.0) + 100 * shift
    return WindowDataset(curves, rows, cap, physics, target, cells)


@pytest.fixture(scope="module")
def real():
    """Training and validation datasets of honest fold 0, split seed 0 (no test cell)."""
    cells = honest_cells(0, 0)
    tr = WindowDataset.from_files(cells["train"])
    va = WindowDataset.from_files(cells["val"][:4])
    scaler = Scaler.fit(tr)
    return cells, tr.set_scaler(scaler), va.set_scaler(scaler), scaler


# ---------- shapes ----------

def test_shapes_toy():
    ds = toy(50, ["a"], 0)
    ds.set_scaler(Scaler.fit(ds))
    x, e, y = ds[3]
    assert x.shape == (N_CURVES, 1000) and e.shape == (N_EXTRA,) and y.shape == ()
    x, e, y = ds[torch.arange(8)]
    assert x.shape == (8, N_CURVES, 1000) and e.shape == (8, N_EXTRA) and y.shape == (8,)
    out = CurveCNN()(x, e)
    assert out.shape == (8,) and torch.isfinite(out).all()


@needs_data
def test_shapes_and_content_real(real):
    cells, tr, va, scaler = real
    x, e, y = tr[torch.arange(16)]
    assert x.shape == (16, 10, 1000) and e.shape == (16, 15) and y.shape == (16,)
    assert x.dtype == e.dtype == y.dtype == torch.float32
    assert CurveCNN()(x, e).shape == (16,)
    # the unscaled pieces are exactly the window file's arrays for these cells
    with np.load(WINDOWS, allow_pickle=False) as z, np.load(COMPACT, allow_pickle=False) as c:
        ids = c["cell_id"]
        keep = np.isin(ids[z["cell_idx"]], cells["train"])
        assert len(tr) == keep.sum()
        assert np.array_equal(tr.target.numpy(), z["target"][keep].astype(np.float32))
        assert np.array_equal(tr.cap.numpy(), z["cap_window"][keep])
        assert np.allclose(tr.physics.numpy(), z["physics"][keep], rtol=1e-6)
        # latest curve of the first window = its compact curve minus the cell's reference;
        # its variance reproduces the stored "spread" physics number
        i = 0
        d = tr.curves[tr.rows[i, 0]].double().numpy()
        assert np.isclose(np.log10(d.var()), z["physics"][keep][i, 2], atol=1e-3)
    assert not hasattr(tr, "t") and not hasattr(tr, "batch")


def test_parameter_count_is_small():
    n = count_parameters(CurveCNN())
    assert n == 14865          # printed in the Step 5B report; change both together


# ---------- no cell in more than one of train / validation / test ----------

@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "splits", "honest_seed0.json")), reason="splits not built")
def test_no_cell_in_two_sides_any_seed_any_fold():
    for seed in SEEDS:
        everything = None
        tested = []
        for fold in range(N_FOLDS):
            c = honest_cells(seed, fold)
            tr, va, te = set(c["train"]), set(c["val"]), set(c["test"])
            assert not tr & va and not tr & te and not va & te
            assert len(tr) + len(va) + len(te) == 83
            assert everything in (None, tr | va | te)
            everything = tr | va | te
            assert 16 <= len(va) <= 17
            tested += c["test"]
        assert sorted(tested) == sorted(everything)     # every cell is a test cell exactly once


def test_train_refuses_shared_cell_and_foreign_scaler(tmp_path):
    a, b = toy(40, ["a", "b"], 0), toy(40, ["b", "c"], 1)
    with pytest.raises(AssertionError, match="both training and validation"):
        train(a, b, Scaler.fit(a), str(tmp_path / "x"), max_epochs=1, quiet=True)
    c = toy(40, ["c"], 2)
    with pytest.raises(AssertionError, match="fitted on the training cells"):
        train(a, c, Scaler.fit(c), str(tmp_path / "y"), max_epochs=1, quiet=True)


@needs_data
def test_windows_belong_to_the_requested_cells_only(real):
    cells, tr, va, _ = real
    assert tr.cells == tuple(cells["train"]) and set(va.cells) <= set(cells["val"])
    assert not set(tr.cells) & set(va.cells) and not (set(tr.cells) | set(va.cells)) & set(cells["test"])


def test_sealed_batches_refused():
    for name in ("MATR_b3c0", "MATR_b4c1"):
        with pytest.raises(SealedBatchError):
            WindowDataset.from_files([name])


# ---------- scaling statistics use training cells only ----------

def test_scaler_uses_training_cells_only_toy():
    tr, va = toy(200, ["a"], 0), toy(200, ["b"], 1, shift=5.0)
    s = Scaler.fit(tr)
    assert s.cells == ("a",)
    assert np.isclose(s.stats["y_mean"], tr.target.double().mean().item())
    assert np.isclose(s.stats["cap_mean"], tr.cap.double().mean().item())
    assert np.allclose(s.stats["phys_std"], tr.physics.double().std(0).numpy())
    assert np.isclose(s.stats["curve_std"], tr.curves.double().std().item())
    # the validation data are very different; had they entered, the numbers would move
    both = torch.cat([tr.target, va.target]).double().mean().item()
    assert abs(s.stats["y_mean"] - both) > 100
    # training items come out standardised, validation items do not
    tr.set_scaler(s), va.set_scaler(s)
    _, e, y = tr[torch.arange(len(tr))]
    assert abs(y.mean()) < 1e-4 and abs(y.std() - 1) < 1e-4
    assert e[:, 10:].mean(0).abs().max() < 1e-3      # each physics number has its own mean
    assert abs(e[:, :10].mean()) < 1e-3              # the 10 capacity values share one mean
    _, e, y = va[torch.arange(len(va))]
    assert abs(y.mean()) > 0.5


@needs_data
def test_scaler_uses_training_cells_only_real(real):
    cells, tr, va, scaler = real
    assert scaler.cells == tuple(cells["train"])
    with np.load(WINDOWS, allow_pickle=False) as z, np.load(COMPACT, allow_pickle=False) as c:
        keep = np.isin(c["cell_id"][z["cell_idx"]], cells["train"])
        y, p = z["target"][keep].astype(np.float64), z["physics"][keep]
    assert np.isclose(scaler.stats["y_mean"], y.mean()) and np.isclose(scaler.stats["y_std"], y.std(ddof=1))
    assert np.allclose(scaler.stats["phys_mean"], p.mean(0), rtol=1e-5)
    assert va.scaler is scaler


def test_unscaled_dataset_cannot_be_read():
    with pytest.raises(RuntimeError, match="no scaler"):
        toy(10, ["a"], 0)[0]


# ---------- the evaluation-only file is never loaded; no cycle counter ----------

@needs_data
def test_dataset_reads_only_allowed_files_and_keys(monkeypatch):
    opened, real_load = [], np.load

    class Spy:
        def __init__(self, z, path):
            self.z, self.path = z, path

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.z.close()

        def __getitem__(self, k):
            opened.append((os.path.abspath(self.path), k))
            return self.z[k]

    monkeypatch.setattr(data_mod.np, "load", lambda path, **kw: Spy(real_load(path, **kw), path))
    cells = honest_cells(0, 0)
    WindowDataset.from_files(cells["train"][:2])
    files = {p for p, _ in opened}
    assert files == {os.path.abspath(WINDOWS), os.path.abspath(COMPACT)}
    assert {k for p, k in opened if p == os.path.abspath(WINDOWS)} == set(WINDOW_KEYS)
    assert {k for p, k in opened if p == os.path.abspath(COMPACT)} == set(COMPACT_KEYS)


def test_allowed_keys_hold_no_counter_and_no_marker():
    assert set(WINDOW_KEYS) == set(MODEL_INPUT_KEYS) | {"target", "cell_idx", "ref_cell_idx", "ref_curves"}
    assert set(COMPACT_KEYS) == {"qdlin", "cell_id"}
    for banned in ("t", "batch", "cycle", "label", "n_record"):
        assert banned not in WINDOW_KEYS and banned not in COMPACT_KEYS
    for mod in (data_mod, model_mod, train_mod):
        src = inspect.getsource(mod)
        assert "dev_window_flags" not in src and "projecte.flags" not in src and "from .flags" not in src
        assert "resistance" not in src.replace("holds no resistance", "")


@needs_data
def test_no_input_is_the_cycle_counter_or_a_marker(real):
    cells, tr, _, _ = real
    with np.load(WINDOWS, allow_pickle=False) as z, np.load(COMPACT, allow_pickle=False) as c:
        keep = np.isin(c["cell_id"][z["cell_idx"]], cells["train"])
        t, batch = z["t"][keep].astype(np.float64), z["batch"][keep].astype(np.float64)
    extras = torch.cat([tr.cap, tr.physics], dim=1).double().numpy()
    assert extras.shape[1] == N_EXTRA
    for j in range(N_EXTRA):
        col = extras[:, j]
        assert not np.array_equal(col, t) and not np.array_equal(col, batch)
        assert abs(np.corrcoef(col, t)[0, 1]) < 0.99      # not the counter in disguise
    flags_path = os.path.join(ROOT, "data", "compact", "dev_window_flags.npz")
    if os.path.exists(flags_path):
        with np.load(flags_path, allow_pickle=False) as f:
            for name in f["flag_names"].tolist():
                flag = f[name][keep].astype(np.float64)
                for j in range(N_EXTRA):
                    assert not np.array_equal(extras[:, j], flag)


# ---------- the network can learn; the loop is repeatable ----------

def _overfit(x, e, y, steps=600):
    torch.manual_seed(0)
    model = CurveCNN()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for i in range(steps):
        if i == 400:
            opt.param_groups[0]["lr"] = 3e-4
        loss = (model(x, e) - y).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (model(x, e) - y).abs().mean().item()


@needs_data
def test_overfits_32_real_windows(real):
    _, tr, _, _ = real
    idx = torch.linspace(0, len(tr) - 1, 32).long()      # 32 windows spread over the training cells
    x, e, y = tr[idx]
    start = (y - y.mean()).abs().mean().item()            # error of always answering the average
    final = _overfit(x, e, y)
    assert final < 0.03 and final < 0.05 * start, (final, start)


def test_overfits_32_toy_windows():
    ds = toy(32, ["a"], 0)
    ds.set_scaler(Scaler.fit(ds))
    x, e, y = ds[torch.arange(32)]
    assert _overfit(x, e, y) < 0.03


def _run(tmp, seed, **kw):
    tr, va = toy(300, ["a", "b"], 0), toy(100, ["c"], 1)
    res = train(tr, va, Scaler.fit(tr), str(tmp), seed=seed, batch_size=64, quiet=True, **kw)
    weights = torch.cat([p.detach().flatten() for p in res["model"].parameters()])
    return res, weights


def test_same_seed_same_result(tmp_path):
    r1, w1 = _run(tmp_path / "a", 7, max_epochs=3)
    r2, w2 = _run(tmp_path / "b", 7, max_epochs=3)
    assert [h["train_loss"] for h in r1["history"]] == [h["train_loss"] for h in r2["history"]]
    assert [h["val_loss"] for h in r1["history"]] == [h["val_loss"] for h in r2["history"]]
    assert torch.equal(w1, w2)
    r3, w3 = _run(tmp_path / "c", 8, max_epochs=3)
    assert not torch.equal(w1, w3)                        # a different seed is a different run


def test_log_checkpoint_and_resume(tmp_path):
    full, w_full = _run(tmp_path / "full", 3, max_epochs=4)
    part, _ = _run(tmp_path / "part", 3, max_epochs=2)                 # "crash" after 2 epochs
    for f in ("last.pt", "best.pt", "log.csv", "config.json"):
        assert os.path.exists(tmp_path / "part" / f)
    assert len(open(tmp_path / "part" / "log.csv").read().strip().splitlines()) == 1 + 2
    resumed, w_res = _run(tmp_path / "part", 3, max_epochs=4)          # continue from last.pt
    assert [h["val_loss"] for h in resumed["history"]] == [h["val_loss"] for h in full["history"]]
    assert torch.equal(w_full, w_res)
    assert len(open(tmp_path / "part" / "log.csv").read().strip().splitlines()) == 1 + 4


def test_early_stopping_and_time_limit(tmp_path):
    res, _ = _run(tmp_path / "es", 0, max_epochs=200, patience=2)
    assert res["stopped"] == "early_stopping"
    assert len(res["history"]) == res["best_epoch"] + 2
    assert res["best_val"] == min(h["val_loss"] for h in res["history"])
    res, _ = _run(tmp_path / "tl", 0, max_epochs=5, max_seconds=0.0)
    assert res["stopped"] == "time_limit" and res["history"] == []
