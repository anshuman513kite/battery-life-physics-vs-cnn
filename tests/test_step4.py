"""Step 4 automated checks: sealed batches, splits, windows and physics numbers.

Updated in Step 4C: 83 cells (b2c40 excluded by decision D4), windows skipped by
the one-cycle validity rule instead of a named cycle. New checks: tests/test_step4c.py.
"""
import importlib.util
import json
import os

import numpy as np
import pytest

from projecte import io
from projecte.curves import REF_CYCLES, cell_difference_curves, load_compact, reference_curve, trailing_median
from projecte.physics import UndefinedSpread, curve_variance, largest_drop, ls_slope, spread_log10
from projecte.splits import SEEDS, easy_split
from projecte.windows import FIRST_T, OFFSETS

ROOT = io.ROOT
needs_data = pytest.mark.skipif(not (os.path.exists(io.COMPACT) and os.path.exists(io.WINDOWS)),
                                reason="compact data not built on this machine")


@pytest.fixture(scope="module")
def compact():
    return load_compact()


@pytest.fixture(scope="module")
def windows():
    with np.load(io.WINDOWS, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---------- sealed batches ----------

@pytest.mark.parametrize("name", ["MATR_b3c0.pkl", "MATR_b3c45.pkl", "MATR_b4c0.pkl", "MATR_b4c44.pkl"])
def test_loader_refuses_batch_3_and_4(name):
    with pytest.raises(io.SealedBatchError):
        io.check_dev_path(os.path.join(io.RAW_DIR, name))
    # The refusal comes before the file is touched: a made-up path gives the same
    # error, not "file not found".
    with pytest.raises(io.SealedBatchError):
        io.load_cell(os.path.join("/nonexistent", name))


def test_loader_accepts_batch_1_and_2_names():
    assert io.check_dev_path("x/MATR_b1c6.pkl") == "MATR_b1c6.pkl"
    assert io.check_dev_path("x/MATR_b2c47.pkl") == "MATR_b2c47.pkl"


@pytest.mark.parametrize("name", ["MATR_b3c0.pkl", "MATR_b4c0.pkl"])
def test_inspect_script_refuses_batch_3_and_4(name):
    spec = importlib.util.spec_from_file_location("inspect_cell", os.path.join(ROOT, "scripts", "inspect_cell.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit):
        mod.main(os.path.join("/nonexistent", name))


@pytest.mark.skipif(not os.path.exists(io.LABELS_ZIP), reason="labels not downloaded")
def test_labels_are_batch_1_and_2_only():
    labels = io.dev_labels()
    assert len(labels) == 84
    assert all(k.startswith(("MATR_b1c", "MATR_b2c")) for k in labels)


# ---------- compact file ----------

@needs_data
def test_compact_has_only_dev_cells_and_no_resistance(compact):
    assert len(compact["cell_id"]) == 84
    assert set(compact["batch"].tolist()) == {1, 2}
    assert all(str(c).startswith(("MATR_b1c", "MATR_b2c")) for c in compact["cell_id"])
    assert not any("resist" in k.lower() or k.lower() == "ir" for k in compact)
    assert compact["qdlin"].dtype == np.float32 and compact["qdlin"].shape[1] == 1000


@needs_data
def test_every_cell_is_cut_at_its_label(compact):
    for c in range(84):
        a, b = compact["start"][c], compact["start"][c + 1]
        cyc = compact["cycle"][a:b]
        assert np.array_equal(cyc, np.arange(1, b - a + 1))          # contiguous from cycle 1
        assert cyc[-1] == min(compact["label"][c], compact["n_record"][c])


# ---------- windows ----------

@needs_data
def test_window_offsets_are_exact(compact, windows):
    assert OFFSETS.tolist() == [0, -5, -10, -15, -20, -25, -30, -35, -40, -45]
    cyc = compact["cycle"][windows["rows"]]
    assert np.array_equal(cyc - windows["t"][:, None], np.broadcast_to(OFFSETS, cyc.shape))


@needs_data
def test_no_window_crosses_two_cells(compact, windows):
    row_cell = np.repeat(np.arange(84), np.diff(compact["start"]))
    assert np.all(row_cell[windows["rows"]] == windows["cell_idx"][:, None])


@needs_data
def test_no_window_uses_a_reference_cycle(compact, windows):
    assert windows["t"].min() == FIRST_T == 60
    assert not np.isin(compact["cycle"][windows["rows"]], REF_CYCLES).any()


@needs_data
def test_targets(compact, windows):
    assert windows["target"].min() >= 0
    assert np.array_equal(windows["target"], compact["label"][windows["cell_idx"]] - windows["t"])


@needs_data
def test_window_count(compact, windows):
    kept = np.diff(compact["start"])[np.unique(windows["cell_idx"])]       # the 83 cells with windows
    assert int(windows["n_possible"]) == int((kept - (FIRST_T - 1)).sum()) == 52585
    assert len(windows["t"]) == int(windows["n_possible"]) - int(windows["n_skipped_invalid"]) == 51714


@needs_data
def test_physics_numbers_are_finite_and_match_definitions(compact, windows):
    P = windows["physics"]
    assert np.all(np.isfinite(P))
    rng = np.random.default_rng(0)
    for i in rng.choice(len(P), 20, replace=False):
        c = int(windows["cell_idx"][i])
        a = int(compact["start"][c])
        local = windows["rows"][i] - a
        diff = cell_difference_curves(compact, c)
        cap = compact["capacity"][windows["rows"][i]]
        cyc = compact["cycle"][windows["rows"][i]]
        spread = np.log10(np.var(diff[local], axis=1))
        expect = [cap[0], np.polyfit(cyc, cap, 1)[0], spread[0], diff[local[0]].min(), np.polyfit(cyc, spread, 1)[0]]
        assert np.allclose(P[i], expect, rtol=1e-9, atol=1e-12)


# ---------- splits ----------

def _honest(seed):
    with open(os.path.join(ROOT, "splits", f"honest_seed{seed}.json")) as fh:
        return json.load(fh)["folds"]


@pytest.mark.parametrize("seed", SEEDS)
def test_honest_split_has_no_cell_on_both_sides(seed):
    folds = _honest(seed)
    everything = [c for f in folds for c in f]
    assert len(everything) == len(set(everything)) == 83          # each cell in exactly one fold
    for k, test in enumerate(folds):
        train = {c for j, f in enumerate(folds) if j != k for c in f}
        assert not train & set(test)
        assert sum(c.startswith("MATR_b1c") for c in test) in (8, 9)   # similar batch share
        assert sum(c.startswith("MATR_b2c") for c in test) in (8, 9)


def test_honest_seeds_give_different_folds():
    assert len({json.dumps(_honest(s)) for s in SEEDS}) == len(SEEDS)


def test_cross_batch_split_has_no_cell_on_both_sides():
    with open(os.path.join(ROOT, "splits", "cross_batch.json")) as fh:
        cb = json.load(fh)
    for name, (tr, te) in {"train_b1_test_b2": ("MATR_b1c", "MATR_b2c"), "train_b2_test_b1": ("MATR_b2c", "MATR_b1c")}.items():
        train, test = cb[name]["train"], cb[name]["test"]
        assert not set(train) & set(test)
        assert all(c.startswith(tr) for c in train) and all(c.startswith(te) for c in test)
        assert len(train) + len(test) == 83


@needs_data
@pytest.mark.parametrize("seed", SEEDS)
def test_easy_split_shares_cells_on_purpose(windows, seed):
    with np.load(os.path.join(ROOT, "splits", f"easy_seed{seed}.npz")) as z:
        test_idx, n = z["test_idx"], int(z["n_windows"])
    assert n == len(windows["t"]) and len(test_idx) == round(0.2 * n)
    assert len(np.unique(test_idx)) == len(test_idx)
    assert np.array_equal(test_idx, easy_split(n, seed))             # reproducible from the seed
    is_test = np.zeros(n, dtype=bool)
    is_test[test_idx] = True
    shared = set(windows["cell_idx"][is_test].tolist()) & set(windows["cell_idx"][~is_test].tolist())
    assert len(shared) == 83                                          # every cell is on both sides


# ---------- physics numbers, hand examples ----------

def test_spread_hand_example_A_is_zero_and_flagged_undefined():
    a = [-0.01, -0.01, -0.01, -0.01]
    assert curve_variance(a) == 0.0
    with pytest.raises(UndefinedSpread):
        spread_log10(curve_variance(a))


def test_spread_hand_example_B_is_0p00015():
    b = [0.0, -0.03, -0.01, 0.0]
    assert np.mean(b) == pytest.approx(-0.01)
    assert curve_variance(b) == pytest.approx(0.00015, rel=1e-12)
    assert spread_log10(curve_variance(b)) == pytest.approx(np.log10(0.00015))
    assert largest_drop(b) == -0.03


def test_fade_rate_of_a_straight_line_is_recovered():
    cycles = 100 + OFFSETS
    capacity = 1.09 - 0.0002 * cycles
    assert ls_slope(cycles, capacity) == pytest.approx(-0.0002, rel=1e-10)
    # hand example from the study guide: 1.070 at cycle 55, 1.061 at cycle 100
    assert ls_slope([55, 100], [1.070, 1.061]) == pytest.approx(-0.0002, rel=1e-10)


def test_reference_is_the_point_by_point_median_of_cycles_6_to_10():
    assert np.median([70.1, 70.0, 75.0, 70.2, 69.9]) == 70.1          # weighing example
    cycles = np.arange(1, 21)
    curves = np.tile(np.linspace(0, 1, 7), (20, 1)) + cycles[:, None] * 0.001
    curves[7] += 5.0                                                   # cycle 8 is wildly off
    ref = reference_curve(curves, cycles)
    assert np.allclose(ref, np.median(curves[[5, 6, 8, 9]], axis=0), atol=0.002)
    assert ref.max() < 2.0                                             # the odd cycle has no pull
    assert REF_CYCLES == (6, 7, 8, 9, 10)


# ---------- smoothing switch ----------

def test_smoothing_is_off_by_default_and_never_looks_ahead():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 4))
    assert trailing_median(x, 1) is x or np.array_equal(trailing_median(x, 1), x)
    for k in (3, 5):
        base = trailing_median(x, k)
        changed = x.copy()
        changed[20:] += 100.0                       # alter only cycles after row 19
        assert np.array_equal(trailing_median(changed, k)[:20], base[:20])
        assert np.array_equal(base[10], np.median(x[10 - k + 1: 11], axis=0))


@needs_data
def test_default_difference_curves_use_single_cycles(compact):
    a = int(compact["start"][6])
    d = cell_difference_curves(compact, 6)
    ref = np.median(compact["qdlin"][a + 5: a + 10].astype(np.float64), axis=0)
    assert np.array_equal(d[99], compact["qdlin"][a + 99].astype(np.float64) - ref)
