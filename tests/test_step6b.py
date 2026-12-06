"""Step 6B tests: scoring uses only test windows, table row counts match the plan,
the win rule reproduces Ansh's hand-made example, life-stage boundaries.

Tests (a)-(d) use synthetic numbers only. Test (e) checks the real CSVs if they exist.
"""
import csv
import importlib.util
import os

import numpy as np
import pytest

from projecte.scoring import (CLEAR, NO_CLEAR, PAIRS, UNIT_MODELS, UNITS, assemble, life_stage, mae,
                              win_rule)
from projecte.splits import SEEDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("score_step6", os.path.join(ROOT, "scripts", "score_step6.py"))
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)

# Row counts promised by config/scoring_plan.md
PLAN_ROWS = {
    "table1_honest.csv": 5,            # M1-M5
    "table2_easy.csv": 4,              # M1-M4
    "table3_cross_batch.csv": 8,       # M1-M4 x 2 directions
    "table4_pairwise.csv": 21,         # 5 pairs x 4 exam units + M4-M5 on honest
    "table5_leak.csv": 4,              # M1-M4
    "table6_batch_shortcut.csv": 8,    # M1-M4 x 2 test batches
    "table7_side_check.csv": 12,       # M1-M3 x 4 exam units
    "flag_tables_F1_F5.csv": 5 * 17 + 13,  # F1-F4b: 5+4+4+4 rows; F5: honest 5 + easy 4 + b1->b2 4
    "flag_pairwise.csv": 2 * (5 * 21 + (6 + 5 + 5)),
    "tableU_uncertainty.csv": 2,       # M4, M5
}


# (a) the win rule, Ansh's hand-made example
def test_win_rule_hand_example():
    cnn = [100, 130, 110, 150, 120]
    forest = [110, 140, 118, 162, 128]
    r = win_rule(cnn, forest, "CNN", "forest")
    # d = -10, -10, -8, -12, -8 -> mean -9.6; deviations .4 .4 1.6 2.4 1.6 -> sum sq 11.2 / 4 = 2.8
    assert r["mean_d"] == pytest.approx(-9.6)
    assert r["sd_d"] == pytest.approx(np.sqrt(2.8)) and round(r["sd_d"], 2) == 1.67
    assert r["verdict"] == f"{CLEAR} for CNN"
    assert (r["a_lower"], r["b_lower"]) == (5, 0)


def test_win_rule_no_clear_difference():
    # d = -10, +10, -10, +10, -1 -> mean -2.2, sd about 9.5: fails |mean| > sd
    r = win_rule([100, 120, 100, 120, 100], [110, 110, 110, 110, 101], "A", "B")
    assert r["verdict"] == NO_CLEAR and (r["a_lower"], r["b_lower"]) == (3, 2)
    # B better in all seeds -> clear advantage for B
    assert win_rule([110, 140, 118, 162, 128], [100, 130, 110, 150, 120], "A", "B")["verdict"] == f"{CLEAR} for B"
    # identical -> mean 0, sd 0 -> no clear difference, 0/5 each
    r = win_rule([5] * 5, [5] * 5)
    assert r["verdict"] == NO_CLEAR and r["a_lower"] == r["b_lower"] == 0


# (b) scoring uses only test windows
def test_scoring_uses_only_test_windows():
    n = 10
    target = np.arange(n, dtype=float) * 10
    test = np.array([2, 5, 7])
    full = assemble(n, [(test, target[test] + [1, -3, 2], test)])
    m, k = mae(full, target)
    assert k == 3 and m == pytest.approx(2.0)
    # changing the answers of non-test windows changes nothing
    t2 = target.copy()
    t2[[0, 1, 3, 4, 6, 8, 9]] += 1e6
    assert mae(full, t2) == (m, k)
    # a mask only ever narrows the test windows
    mask = np.zeros(n, bool)
    mask[[0, 1, 5]] = True
    assert mae(full, target, mask) == (pytest.approx(3.0), 1)
    # files whose ids differ from the run's test windows are refused
    with pytest.raises(ValueError):
        assemble(n, [(np.array([2, 5, 8]), np.zeros(3), test)])
    with pytest.raises(ValueError):          # a window predicted twice (two folds overlap)
        assemble(n, [(test, np.zeros(3), test), (np.array([5]), np.zeros(1), np.array([5]))])
    with pytest.raises(ValueError):
        assemble(n, [(test, np.array([0, np.nan, 0]), test)])


# (c) life stages: thirds of the cell's own life, boundaries as the plan says
def test_life_stage_boundaries():
    # life L = t + target = 300: t 99 early, 100 middle (r = 1/3), 199 middle, 200 late (r = 2/3), 300 late
    t = np.array([0, 99, 100, 199, 200, 300])
    target = 300 - t
    assert life_stage(t, target).tolist() == [0, 0, 1, 1, 2, 2]


# (d) table builders give the plan's row counts (synthetic scores)
def _synthetic_lookup():
    rng = np.random.default_rng(0)
    subs = list(score.subsets({"t": np.array([1, 2]), "target": np.array([5, 5]), "batch": np.array([1, 2])},
                              {k: np.zeros(2, bool) for k in ("cap_off_neighbours", "interruption_sign",
                                                              "valid_at_B0005", "cell_is_b1c0", "label_on_dip")}))
    S = []
    for u in UNITS:
        for m in UNIT_MODELS[u]:
            for v in (("headline", "side_check") if m in ("M1", "M2", "M3") else ("headline",)):
                for sub in subs:
                    for s in SEEDS:
                        S.append({"unit": u, "model": m, "variant": v, "subset": sub, "seed": s,
                                  "n_windows": 10, "n_cells": 2, "mae_cycles": float(rng.uniform(50, 200))})
    return score.Lookup(S)


def test_table_row_counts_synthetic():
    L = _synthetic_lookup()
    t3 = score.score_table(L, "cross_b1tob2", UNIT_MODELS["cross_b1tob2"]) + \
        score.score_table(L, "cross_b2tob1", UNIT_MODELS["cross_b2tob1"])
    fr, fp = score.flag_rows(L)
    got = {"table1_honest.csv": len(score.score_table(L, "honest", UNIT_MODELS["honest"])),
           "table2_easy.csv": len(score.score_table(L, "easy", UNIT_MODELS["easy"])),
           "table3_cross_batch.csv": len(t3),
           "table4_pairwise.csv": len([r for u in UNITS for r in score.pair_rows(L, u)]),
           "table5_leak.csv": len(score.leak_rows(L)),
           "table6_batch_shortcut.csv": len(score.shortcut_rows(L)),
           "table7_side_check.csv": len(score.side_rows(L)),
           "flag_tables_F1_F5.csv": len(fr), "flag_pairwise.csv": len(fp)}
    for k, v in got.items():
        assert v == PLAN_ROWS[k], k
    pairs = [r["pair"] for r in score.pair_rows(L, "honest")]
    assert pairs == [f"{a}-{b}" for a, b in PAIRS] + ["M4-M5"]
    assert "M4-M5" not in [r["pair"] for r in score.pair_rows(L, "easy")]
    assert all(r["label"] == "side check, not the headline" for r in score.side_rows(L))


# (e) the real output files, if Step 6B has been run
@pytest.mark.skipif(not os.path.exists(os.path.join(score.OUT, "table1_honest.csv")), reason="scores not computed")
def test_real_csv_row_counts():
    for name, n in PLAN_ROWS.items():
        with open(os.path.join(score.OUT, name)) as fh:
            assert len(list(csv.DictReader(fh))) == n, name
    with open(os.path.join(score.OUT, "scores_per_seed.csv")) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:   # honest exam: every seed scores all 51,714 windows, each once
        if r["unit"] == "honest" and r["subset"] == "all":
            assert int(r["n_windows"]) == 51714 and int(r["n_cells"]) == 83
