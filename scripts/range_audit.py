"""Step 4C range audit (process rule from Step 4B, item 19): by batch, the range of the
capacity value of every cycle used in a window and of each of the five physics numbers,
against the fixed bounds in RANGE_BOUNDS (tests/test_step4c.py checks the same bounds;
they are also written in NOTES.md). Writes results/step4c_range_audit.csv.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.curves import load_compact  # noqa: E402
from projecte.io import WINDOWS  # noqa: E402
from projecte.ranges import RANGE_BOUNDS  # noqa: E402

compact = load_compact()
with np.load(WINDOWS, allow_pickle=False) as z:
    W = {k: z[k] for k in z.files}
rows_out = []
print(f"{'quantity':16s} batch {'min':>11s} {'p1':>11s} {'median':>11s} {'p99':>11s} {'max':>11s}   bounds            inside")
for bt in (1, 2):
    m = W["batch"] == bt
    used = np.unique(W["rows"][m])
    series = {"capacity": compact["capacity"][used].astype(np.float64)}
    for j, n in enumerate(W["physics_names"]):
        series[str(n)] = W["physics"][m, j]
    for name, v in series.items():
        lo, hi = RANGE_BOUNDS[name]
        q = np.percentile(v, [0, 1, 50, 99, 100])
        ok = bool(lo <= q[0] and q[-1] <= hi)
        rows_out.append([name, bt, len(v), *[float(f"{x:.6g}") for x in q], lo, hi, ok])
        print(f"{name:16s} {bt:5d} " + " ".join(f"{x:11.6g}" for x in q) + f"   [{lo}, {hi}]".ljust(18) + f" {ok}")
with open(os.path.join(ROOT, "results", "step4c_range_audit.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["quantity", "batch", "n", "min", "p1", "median", "p99", "max", "bound_lo", "bound_hi", "inside"])
    w.writerows(rows_out)
print("all inside bounds:", all(r[-1] for r in rows_out))
