"""Step 4C, R1: what the validity rule (R, B at 0.02, E) would remove. IN MEMORY ONLY.

Writes no data, window or split file. Prints the counts asked for in R1 and
stops with exit code 2 if any kept cell would lose more than 25% of its
windows, or if any kept cell has fewer than 3 valid reference cycles (D6).
Loss is measured against the full number of possible windows of the cell
(kept cycles - 59), i.e. before any cycle is skipped.
"""
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.curves import REF_CYCLES, cell_rows, load_compact  # noqa: E402
from projecte.validity import cycle_checks, end_gap, excluded_cells  # noqa: E402
from projecte.windows import FIRST_T, OFFSETS  # noqa: E402

compact = load_compact()
names = [str(x) for x in compact["cell_id"]]
excl = excluded_cells()
keep_cells = [c for c, n in enumerate(names) if n not in excl]
print(f"cells in compact file {len(names)}; excluded by decision (config file): {sorted(excl)}; kept {len(keep_cells)}")

combo_names = ("R only", "B only", "E only", "R+B", "R+E", "B+E", "R+B+E", "any")
tab = {1: Counter(), 2: Counter()}
e_only_by_cell = {}
win_left = Counter(); win_full = Counter()
per_cell = []
ref_valid = {}
for c in keep_cells:
    a, b = cell_rows(compact, c)
    q, cap, cyc = compact["qdlin"][a:b], compact["capacity"][a:b], compact["cycle"][a:b].astype(int)
    k = cycle_checks(q, cap)
    R, B, E = k["fail_R"], k["fail_B"], k["fail_E"]
    bt = int(compact["batch"][c])
    for lab, m in zip(combo_names, (R & ~B & ~E, B & ~R & ~E, E & ~R & ~B, R & B & ~E, R & E & ~B, B & E & ~R, R & B & E, R | B | E)):
        tab[bt][lab] += int(m.sum())
    eo = np.where(E & ~R & ~B)[0]
    if len(eo):
        g = end_gap(q[eo], cap[eo])
        e_only_by_cell[names[c]] = list(zip(cyc[eo].tolist(), np.round(g, 4).tolist()))
    t = np.arange(FIRST_T, cyc[-1] + 1)
    wc = t[:, None] + OFFSETS[None, :]
    ok = k["valid"][wc - 1].all(axis=1)
    win_full[bt] += len(t); win_left[bt] += int(ok.sum())
    per_cell.append((names[c], bt, len(t), int(ok.sum())))
    rv = k["valid"][np.isin(cyc, REF_CYCLES)]
    ref_valid[names[c]] = int(rv.sum())

print("\nCycles failing each combination of checks (kept cycles, without the excluded cell):")
print(f"  {'':8s}" + "".join(f"{x:>8s}" for x in combo_names))
for bt in (1, 2):
    print(f"  batch {bt} " + "".join(f"{tab[bt][x]:8d}" for x in combo_names))
print(f"  both    " + "".join(f"{tab[1][x] + tab[2][x]:8d}" for x in combo_names))

print("\nCycles failing E only, by cell (cycle: gap in Ah):")
for n, lst in e_only_by_cell.items():
    print(f"  {n}: {len(lst)}: " + "; ".join(f"{cy}: {g:+.4f}" for cy, g in lst))

print("\nWindows left per batch (of the full number possible):")
for bt in (1, 2):
    print(f"  batch {bt}: {win_left[bt]} of {win_full[bt]} (lost {win_full[bt] - win_left[bt]})")
print(f"  total: {sum(win_left.values())} of {sum(win_full.values())}")
pc = sorted(per_cell, key=lambda r: r[3])
print(f"smallest number of windows in any cell: {pc[0][3]} ({pc[0][0]}, of {pc[0][2]} possible)")
loss = sorted(((1 - left / full, n, full, left) for n, bt, full, left in per_cell), reverse=True)
print("largest losses: " + "; ".join(f"{n} {100 * f:.1f}% ({full - left} of {full})" for f, n, full, left in loss[:8]))
print("valid reference cycles (of 5) per cell: " + str(dict(Counter(ref_valid.values()))))
print("  cells with fewer than 5: " + "; ".join(f"{n} {v}" for n, v in ref_valid.items() if v < 5))

stop = False
over = [(n, f) for f, n, full, left in loss if f > 0.25]
if over:
    print("STOP: cells losing more than 25% of their windows: " + "; ".join(f"{n} {100 * f:.1f}%" for n, f in over)); stop = True
few = [n for n, v in ref_valid.items() if v < 3]
if few:
    print("STOP: cells with fewer than 3 valid reference cycles: " + ", ".join(few)); stop = True
print("R1 verdict:", "STOP" if stop else "OK to rebuild")
sys.exit(2 if stop else 0)
