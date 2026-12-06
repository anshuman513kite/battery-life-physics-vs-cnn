"""Window index and physics numbers for every prediction point.

A window ends at cycle t and holds the curves at t, t-5, ..., t-45 of ONE cell.
- First t is 60, so the oldest curve (t-45 = 15) is never one of the reference
  cycles 6-10.
- Last t is the last kept cycle (cells are cut at their labelled end of life).
- target = label - t (remaining cycles).
- A cycle is valid only if it passes checks R, B (0.02) and E
  (projecte/validity.py). Any window containing an invalid cycle is skipped.
  Nothing is repaired. The same rule applies to every cell, and no cycle is
  named anywhere (Step 4C, decisions D3 and D5).
- Cells excluded by a recorded decision (D4) are read from
  config/v0_1_excluded_cells.json and get no window and no reference.
- The reference uses only valid cycles among 6-10 (D6).
"""
import numpy as np

from .curves import REF_CYCLES, cell_difference_curves, cell_reference, cell_rows, cell_validity
from .physics import PHYSICS_NAMES, curve_variance, largest_drop, ls_slope, spread_log10
from .validity import B_TOL, E_HI, E_LO, R_HI, R_LO, excluded_cells

OFFSETS = np.arange(0, -50, -5)  # 0, -5, ..., -45
FIRST_T = 60
# The only arrays a model may read from the window file (with `target` as the answer).
# Evaluation flags live in a separate file and are never among these.
MODEL_INPUT_KEYS = ("rows", "cap_window", "physics")


def build_windows(compact, smooth=1, excluded=None):
    """Return the window index and physics numbers as a dict of arrays."""
    if excluded is None:
        excluded = excluded_cells()
    n_rows = int(compact["start"][-1])
    out = {k: [] for k in ("cell_idx", "t", "target", "rows", "cap_window", "physics")}
    row_checks = {k: np.zeros(n_rows, dtype=bool) for k in ("fail_R", "fail_B", "fail_E", "valid")}
    ref_cells, ref_curves, ref_used = [], [], []
    n_possible = n_skipped = 0
    for c, cell in enumerate(compact["cell_id"]):
        if str(cell) in excluded:
            continue
        a, b = cell_rows(compact, c)
        cyc = compact["cycle"][a:b].astype(np.int64)
        cap = compact["capacity"][a:b].astype(np.float64)
        label = int(compact["label"][c])
        assert np.array_equal(cyc, np.arange(1, len(cyc) + 1)), cell

        checks = cell_validity(compact, c)
        for k in row_checks:
            row_checks[k][a:b] = checks[k]
        ref, used_rows = cell_reference(compact, c)   # raises if fewer than 3 valid (D6)
        ref_cells.append(c)
        ref_curves.append(ref)
        ref_used.append(used_rows[np.isin(cyc, REF_CYCLES)])

        t = np.arange(FIRST_T, cyc[-1] + 1)
        win_cyc = t[:, None] + OFFSETS[None, :]          # (W, 10) cycle numbers
        assert win_cyc.min() > max(REF_CYCLES)
        keep = checks["valid"][win_cyc - 1].all(axis=1)
        n_possible += len(t)
        n_skipped += int((~keep).sum())
        t, win_cyc = t[keep], win_cyc[keep]
        local = win_cyc - 1                               # row inside the cell

        diff = cell_difference_curves(compact, c, smooth)
        var = curve_variance(diff)
        used = np.unique(local)
        spread = np.full(len(cyc), np.nan)
        spread[used] = spread_log10(var[used])            # raises if any variance is not > 0
        drop = largest_drop(diff)

        phys = np.column_stack([
            cap[local[:, 0]],
            ls_slope(win_cyc, cap[local]),
            spread[local[:, 0]],
            drop[local[:, 0]],
            ls_slope(win_cyc, spread[local]),
        ])
        out["cell_idx"].append(np.full(len(t), c, dtype=np.int16))
        out["t"].append(t.astype(np.int32))
        out["target"].append((label - t).astype(np.int32))
        out["rows"].append((a + local).astype(np.int32))
        out["cap_window"].append(cap[local].astype(np.float32))
        out["physics"].append(phys)
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["batch"] = compact["batch"][res["cell_idx"]]
    res["offsets"] = OFFSETS.astype(np.int32)
    res["physics_names"] = np.array(PHYSICS_NAMES)
    res["n_possible"] = np.array(n_possible)
    res["n_skipped_invalid"] = np.array(n_skipped)
    res["smooth"] = np.array(smooth)
    # validity of every compact row (rows of excluded cells stay False and are never used)
    for k, v in row_checks.items():
        res[f"row_{k}"] = v
    res["ref_cell_idx"] = np.array(ref_cells, dtype=np.int16)
    res["ref_curves"] = np.array(ref_curves)
    res["ref_cycles"] = np.array(REF_CYCLES, dtype=np.int32)
    res["ref_used"] = np.array(ref_used)                  # (cells, 5): which of cycles 6-10 entered
    res["rule"] = np.array([R_LO, R_HI, B_TOL, E_LO, E_HI])
    res["rule_names"] = np.array(["R_lo", "R_hi", "B_tol", "E_lo", "E_hi"])
    return res
