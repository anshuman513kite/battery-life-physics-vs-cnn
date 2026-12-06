"""B3 + B4 (rebuilt in Step 4C): window index and the five physics numbers
-> data/compact/dev_windows.npz.

Validity rule R + B(0.02) + E applied to every cell; cells excluded by a
recorded decision are read from config/v0_1_excluded_cells.json. No cycle or
cell is named in this script. Stops with an error (UndefinedSpread) if any
difference curve used in a window has zero variance, and with
TooFewValidReferenceCycles if a cell has fewer than 3 valid cycles among 6-10.
Smoothing is off (single-cycle curves).
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.curves import load_compact  # noqa: E402
from projecte.io import WINDOWS  # noqa: E402
from projecte.physics import PHYSICS_NAMES  # noqa: E402
from projecte.validity import excluded_cells  # noqa: E402
from projecte.windows import build_windows  # noqa: E402

compact = load_compact()
excl = excluded_cells()
w = build_windows(compact, smooth=1, excluded=excl)
np.savez(WINDOWS, **w)
n = len(w["t"])
cells = np.unique(w["cell_idx"])
print(f"cells excluded by decision: {sorted(excl)}; cells with windows: {len(cells)}")
print(f"windows {n}  (batch 1: {(w['batch'] == 1).sum()}, batch 2: {(w['batch'] == 2).sum()}); "
      f"possible {int(w['n_possible'])}; skipped for an invalid cycle: {int(w['n_skipped_invalid'])}")
print(f"t from {w['t'].min()} to {w['t'].max()}; target from {w['target'].min()} to {w['target'].max()}")
per_cell = np.bincount(w["cell_idx"], minlength=len(compact["cell_id"]))[cells]
print(f"windows per cell: min {per_cell.min()} median {int(np.median(per_cell))} max {per_cell.max()}")
print(f"file {WINDOWS}: {os.path.getsize(WINDOWS):,} bytes")
used = w["ref_used"].sum(axis=1)
print(f"valid reference cycles per cell: {dict(zip(*[x.tolist() for x in np.unique(used, return_counts=True)]))}")
for i in np.where(used < 5)[0]:
    c = int(w["ref_cell_idx"][i])
    print(f"  {compact['cell_id'][c]}: reference from cycles {w['ref_cycles'][w['ref_used'][i]].tolist()}")
P = w["physics"]
print("all physics numbers finite:", bool(np.all(np.isfinite(P))))
for j, name in enumerate(PHYSICS_NAMES):
    print(f"  {name:14s} min {P[:, j].min(): .6g}  median {np.median(P[:, j]): .6g}  max {P[:, j].max(): .6g}")
print(f"smallest variance used: {10 ** P[:, 2].min():.3e} (spread {P[:, 2].min():.2f})")

# Check E alone removes the cycle Step 4 excluded by name. The cell and cycle are
# found here by the rule (flat curve: passes R and B, fails E), not by name.
fR, fB, fE = w["row_fail_R"], w["row_fail_B"], w["row_fail_E"]
only_E = np.where(fE & ~fR & ~fB)[0]
gap = compact["capacity"][only_E] - compact["qdlin"][only_E, -1].astype(np.float64)
row_cell = np.repeat(np.arange(len(compact["cell_id"])), np.diff(compact["start"]))
print(f"cycles failing E only: {len(only_E)}; with gap above the upper bound: "
      + "; ".join(f"{compact['cell_id'][row_cell[i]]}/{compact['cycle'][i]} (gap {g:+.4f} Ah, curve max {compact['qdlin'][i].max():.4f})"
                  for i, g in zip(only_E, gap) if g > 0.2))
neg = gap < 0
print(f"  with gap below 0: {int(neg.sum())} cycles in cells {sorted(set(str(compact['cell_id'][row_cell[i]]) for i in only_E[neg]))}")
