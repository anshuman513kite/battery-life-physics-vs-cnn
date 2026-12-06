"""Step 4C checks: the one-cycle validity rule (R, B, E), the excluded cell, references
built from valid cycles only, evaluation flags kept out of model inputs, and a range
audit by batch.

Tests may name cells and cycles (to check them); pipeline code may not (see
test_no_cell_or_cycle_is_excluded_by_name_in_the_code).
"""
import csv
import json
import os
import re

import numpy as np
import pytest

from projecte import curves, io
from projecte.flags import label_on_dip
from projecte.curves import (REF_CYCLES, TooFewValidReferenceCycles, cell_rows, load_compact,
                             reference_curve)
from projecte.ranges import RANGE_BOUNDS
from projecte.splits import SEEDS
from projecte.validity import (B_TOL, E_HI, E_LO, R_HI, R_LO, backward, cycle_checks, end_gap,
                               excluded_cells, fails_B, fails_E, fails_R)
from projecte.windows import MODEL_INPUT_KEYS

ROOT = io.ROOT
FLAGS = os.path.join(ROOT, "data", "compact", "dev_window_flags.npz")
needs_data = pytest.mark.skipif(not (os.path.exists(io.COMPACT) and os.path.exists(io.WINDOWS)),
                                reason="compact data not built on this machine")
EXCLUDED = "MATR_b2c40"


@pytest.fixture(scope="module")
def compact():
    return load_compact()


@pytest.fixture(scope="module")
def windows():
    with np.load(io.WINDOWS, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def all_checks(compact):
    return cycle_checks(compact["qdlin"], compact["capacity"])


def _idx(compact, name):
    return [str(x) for x in compact["cell_id"]].index(name)


# ---------- the rule itself, hand examples ----------

def test_rule_constants_are_the_decided_ones():
    assert (R_LO, R_HI, B_TOL, E_LO, E_HI) == (-0.05, 1.2, 0.02, 0.0, 0.2)


def test_check_B_hand_example_from_the_study_guide():
    q = np.array([0.40, 0.45, 0.40, 0.48, 0.47])      # backward steps 0.05 and 0.01
    assert backward(q) == pytest.approx(0.06)
    assert fails_B(q) and not fails_R(q)


def test_check_E_hand_example_b1c3_cycle_100():
    q = np.linspace(0.0, 1.0662, 1000)                 # the curve stops counting at 2.0 V ...
    assert end_gap(q, 1.0847) == pytest.approx(0.0185)  # ... the trip total is a little more
    assert not fails_E(q, 1.0847)
    assert fails_E(q, 1.0662 - 0.001)                  # total below the 2.0 V reading: impossible
    assert fails_E(q, 1.0662 + 1.0)                    # 1 Ah above it: impossible
    assert not fails_E(q, 1.0662 + 0.2) and not fails_E(q, 1.0662)   # both bounds are allowed


# ---------- windows ----------

@needs_data
def test_no_window_contains_a_cycle_failing_R_B_or_E(compact, windows, all_checks):
    used = np.unique(windows["rows"])
    q = compact["qdlin"][used]
    assert not fails_R(q).any()
    assert not fails_B(q).any()
    assert not fails_E(q, compact["capacity"][used]).any()
    # the stored per-row validity agrees with a fresh computation for every kept cell
    kept_rows = np.concatenate([np.arange(*cell_rows(compact, c)) for c in np.unique(windows["cell_idx"])])
    assert np.array_equal(windows["row_valid"][kept_rows], all_checks["valid"][kept_rows])


@needs_data
def test_every_window_that_could_exist_is_kept_unless_it_holds_an_invalid_cycle(compact, windows, all_checks):
    for c in np.unique(windows["cell_idx"]):
        a, b = cell_rows(compact, int(c))
        t = np.arange(60, b - a + 1)
        ok = all_checks["valid"][a + (t[:, None] + np.arange(0, -50, -5)[None, :]) - 1].all(axis=1)
        assert np.array_equal(windows["t"][windows["cell_idx"] == c], t[ok])


@needs_data
def test_check_E_alone_removes_b2c27_cycle_118(compact, windows, all_checks):
    c = _idx(compact, "MATR_b2c27")
    i = int(compact["start"][c]) + 118 - 1
    assert int(compact["cycle"][i]) == 118
    assert not all_checks["fail_R"][i] and not all_checks["fail_B"][i] and all_checks["fail_E"][i]
    assert not np.isin(i, windows["rows"])
    # windows ending at 118, 123, ..., 163 are the ten that contain it
    t_c = set(windows["t"][windows["cell_idx"] == c].tolist())
    assert not t_c & set(range(118, 164, 5))


# ---------- the excluded cell ----------

@needs_data
def test_b2c40_appears_in_no_window_split_or_reference(compact, windows):
    c = _idx(compact, EXCLUDED)
    assert c not in windows["cell_idx"]
    assert c not in windows["ref_cell_idx"]
    a, b = cell_rows(compact, c)
    assert not ((windows["rows"] >= a) & (windows["rows"] < b)).any()
    for s in SEEDS:
        with open(os.path.join(ROOT, "splits", f"honest_seed{s}.json")) as fh:
            assert EXCLUDED not in json.dumps(json.load(fh))
        with np.load(os.path.join(ROOT, "splits", f"easy_seed{s}.npz")) as z:
            assert int(z["n_windows"]) == len(windows["t"])          # easy split indexes the 83-cell file
    with open(os.path.join(ROOT, "splits", "cross_batch.json")) as fh:
        assert EXCLUDED not in fh.read()
    if os.path.exists(FLAGS):
        with np.load(FLAGS) as z:
            assert c not in z["cell_idx"]


def test_exclusion_record_names_cells_only_with_a_decision_and_reason():
    with open(os.path.join(ROOT, "config", "v0_1_excluded_cells.json")) as fh:
        rec = json.load(fh)["excluded"]
    assert set(rec) == {EXCLUDED} == excluded_cells()
    for name, r in rec.items():
        assert re.fullmatch(r"MATR_b[12]c\d+", name)                 # a whole cell, never a cycle
        assert r["decision"] and r["reason"] and r["disclosed"] is True


def test_no_cell_or_cycle_is_excluded_by_name_in_the_code():
    files = [os.path.join(ROOT, "projecte", f) for f in os.listdir(os.path.join(ROOT, "projecte")) if f.endswith(".py")]
    files += [os.path.join(ROOT, "scripts", f) for f in ("build_compact.py", "build_windows.py", "make_splits.py",
                                                          "precheck_validity.py")]
    pattern = re.compile(r"b[1-4]c\d+")
    for f in files:
        with open(f) as fh:
            text = fh.read()
        assert not pattern.search(text), f"{os.path.basename(f)} names a cell: {pattern.search(text).group()}"
        assert "FLAGGED_CYCLES" not in text
    assert not hasattr(curves, "FLAGGED_CYCLES")


# ---------- references ----------

@needs_data
def test_every_reference_uses_only_valid_cycles(compact, windows, all_checks):
    assert windows["ref_cycles"].tolist() == list(REF_CYCLES)
    assert len(windows["ref_cell_idx"]) == 83
    for k, c in enumerate(windows["ref_cell_idx"]):
        a, _ = cell_rows(compact, int(c))
        rows = a + np.array(REF_CYCLES) - 1
        used = windows["ref_used"][k]
        assert np.array_equal(used, all_checks["valid"][rows])       # every valid one, and only valid ones
        assert used.sum() >= 3
        expect = np.median(compact["qdlin"][rows[used]].astype(np.float64), axis=0)
        assert np.array_equal(windows["ref_curves"][k], expect)


@needs_data
def test_b1c41_reference_leaves_out_its_cycle_10(compact, windows):
    k = windows["ref_cell_idx"].tolist().index(_idx(compact, "MATR_b1c41"))
    assert windows["ref_used"][k].tolist() == [True, True, True, True, False]


def test_reference_needs_at_least_three_valid_cycles():
    cycles = np.arange(1, 21)
    q = np.tile(np.linspace(0, 1, 7), (20, 1))
    valid = np.ones(20, bool)
    valid[[5, 6]] = False                                            # cycles 6 and 7 invalid: 3 left
    assert np.allclose(reference_curve(q, cycles, valid), q[0])
    valid[7] = False                                                 # only 2 left
    with pytest.raises(TooFewValidReferenceCycles):
        reference_curve(q, cycles, valid)


# ---------- evaluation flags stay out of model inputs ----------

@needs_data
@pytest.mark.skipif(not os.path.exists(FLAGS), reason="flags file not built")
def test_no_evaluation_flag_appears_in_any_model_input_array(windows):
    with np.load(FLAGS) as z:
        flags = {k: z[k] for k in z.files}
    names = flags["flag_names"].tolist()
    assert names == ["cap_off_neighbours", "interruption_sign", "valid_at_B0005", "cell_is_b1c0", "label_on_dip"]
    assert np.array_equal(flags["cell_idx"], windows["cell_idx"]) and np.array_equal(flags["t"], windows["t"])
    assert set(MODEL_INPUT_KEYS) == {"rows", "cap_window", "physics"}
    assert not any(n in k for n in names for k in windows)          # no flag stored in the window file
    assert windows["physics_names"].tolist() == ["capacity_now", "fade_rate", "spread", "largest_drop", "spread_growth"]
    for key in MODEL_INPUT_KEYS:
        x = windows[key].reshape(len(windows["t"]), -1).astype(np.float64)
        for n in names:
            f = flags[n].astype(np.float64)
            assert not any(np.array_equal(x[:, j], f) for j in range(x.shape[1])), (key, n)


# ---------- label-dip flag (Step 5A-2, Desk 2 D1) ----------

def test_label_on_dip_rule_hand_example():
    cap = np.array([1.00, 0.99, 0.98, 0.97, 0.96, 0.95, 0.94])
    # label 7: capacity 0.94, median of cycles 3-6 (0.98, 0.97, 0.96, 0.95) = 0.965; 0.94 - 0.965 = -0.025 -> dip
    assert label_on_dip(cap, 7, 7)
    cap2 = cap.copy(); cap2[6] = 0.962                     # -0.003: not more than 0.005 below
    assert not label_on_dip(cap2, 7, 7)
    assert not label_on_dip(cap, 8, 7)                     # label beyond the 7-cycle record: never a dip


@needs_data
@pytest.mark.skipif(not os.path.exists(FLAGS), reason="flags file not built")
def test_label_dip_flag_marks_exactly_9_cells_all_in_batch_2(compact):
    with np.load(FLAGS) as z:
        f, cidx = z["label_on_dip"], z["cell_idx"]
    cells = np.unique(cidx[f])
    assert len(cells) == 9
    assert set(compact["batch"][cells].tolist()) == {2}
    for c in cells:                                        # a per-cell flag: every window of the cell
        assert f[cidx == c].all()
    with open(os.path.join(ROOT, "results", "step4c_q2_label_dips.csv")) as fh:
        expect = {r["cell"] for r in csv.DictReader(fh) if r["dip_more_than_0.005"] == "True"}
    assert {str(compact["cell_id"][c]) for c in cells} == expect   # same cells as the Step 4C Q2 table


# ---------- range audit by batch ----------

@needs_data
@pytest.mark.parametrize("batch", (1, 2))
def test_range_audit_by_batch(compact, windows, batch):
    m = windows["batch"] == batch
    assert m.any()
    cap = compact["capacity"][np.unique(windows["rows"][m])]
    lo, hi = RANGE_BOUNDS["capacity"]
    assert lo <= cap.min() and cap.max() <= hi
    for j, n in enumerate(windows["physics_names"]):
        v = windows["physics"][m, j]
        lo, hi = RANGE_BOUNDS[str(n)]
        assert np.all(np.isfinite(v))
        assert lo <= v.min() and v.max() <= hi, (str(n), batch, v.min(), v.max())


def test_range_bounds_would_have_caught_the_step4_corruption():
    assert not RANGE_BOUNDS["largest_drop"][0] <= -1186.37
    assert not RANGE_BOUNDS["largest_drop"][0] <= -14.99
    assert not 4.07 <= RANGE_BOUNDS["spread"][1]
    assert not 0.00135 <= RANGE_BOUNDS["fade_rate"][1]
