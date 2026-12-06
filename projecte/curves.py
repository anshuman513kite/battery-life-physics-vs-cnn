"""Compact data: loading, the reference curve and difference curves.

Design (STUDY_GUIDE, Step 2 addendum, decisions of 11 Nov 2026):
- Reference curve = point-by-point median of the cell's own cycles 6-10,
  using only those that pass checks R, B and E (D6, 11 Nov 2026). At least 3
  of the 5 must be valid; otherwise an error is raised (stop and report).
- Every later curve is used as a difference from that reference.
- Smoothing is ONE switch (`smooth`), off by default (smooth=1 means each
  curve is the single recorded cycle). smooth=k replaces the curve at cycle t
  by the point-by-point median of cycles t-k+1 ... t of the same cell. It never
  looks at cycles after t. The reference is always built from the raw curves.
  (Smoothing is off for v0.1, D1; with smoothing on, invalid cycles would enter
  the medians, so it would need its own rule before being switched on.)
No cell or cycle is named here: validity comes from projecte/validity.py.
"""
import numpy as np

from .io import COMPACT
from .validity import cycle_checks

REF_CYCLES = (6, 7, 8, 9, 10)
MIN_VALID_REF = 3   # D6


class TooFewValidReferenceCycles(ValueError):
    """Fewer than MIN_VALID_REF of cycles 6-10 pass R, B and E (D6: stop and report)."""


def load_compact(path=COMPACT):
    """Load the compact file fully into memory as a dict of numpy arrays."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def trailing_median(curves, k):
    """Point-by-point median of each row with the k-1 rows before it (one cell).

    Row i uses rows max(0, i-k+1) ... i only: nothing after i.
    """
    curves = np.asarray(curves)
    if k == 1:
        return curves
    out = np.empty_like(curves)
    for i in range(len(curves)):
        out[i] = np.median(curves[max(0, i - k + 1): i + 1], axis=0)
    return out


def cell_rows(compact, c):
    """Row range (start, stop) of cell number c in the compact arrays."""
    return int(compact["start"][c]), int(compact["start"][c + 1])


def reference_rows(cycles, valid=None):
    """Boolean mask of the rows used for the reference: cycles 6-10 that are valid.

    valid: per-row validity (R, B and E); None means every row counts as valid
    (used only by hand examples). Raises TooFewValidReferenceCycles below 3.
    """
    cycles = np.asarray(cycles)
    in_ref = np.isin(cycles, REF_CYCLES)
    if in_ref.sum() != len(REF_CYCLES):
        raise ValueError("reference cycles 6-10 are not all present")
    use = in_ref if valid is None else in_ref & np.asarray(valid, dtype=bool)
    if use.sum() < MIN_VALID_REF:
        raise TooFewValidReferenceCycles(
            f"only {int(use.sum())} of cycles 6-10 are valid; at least {MIN_VALID_REF} are needed")
    return use


def reference_curve(curves, cycles, valid=None):
    """Point-by-point median of the valid rows among cycles 6-10."""
    use = reference_rows(cycles, valid)
    return np.median(np.asarray(curves, dtype=np.float64)[use], axis=0)


def cell_validity(compact, c):
    """Per-row checks of one cell (dict of boolean arrays from validity.cycle_checks)."""
    a, b = cell_rows(compact, c)
    return cycle_checks(compact["qdlin"][a:b], compact["capacity"][a:b])


def cell_reference(compact, c):
    """(reference curve, mask of the rows used) for one cell, under D6."""
    a, b = cell_rows(compact, c)
    valid = cell_validity(compact, c)["valid"]
    cyc = compact["cycle"][a:b]
    return reference_curve(compact["qdlin"][a:b], cyc, valid), reference_rows(cyc, valid)


def cell_difference_curves(compact, c, smooth=1):
    """Difference curves of one cell: (curve at each cycle) - (its reference). float64."""
    a, b = cell_rows(compact, c)
    raw = compact["qdlin"][a:b]
    ref, _ = cell_reference(compact, c)
    cur = trailing_median(raw, smooth).astype(np.float64)
    return cur - ref
