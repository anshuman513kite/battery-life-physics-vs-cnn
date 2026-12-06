"""B1: is each cell's cycle 10 a sound reference? Compare it with cycles 8-12.

For cycle 10 of every development cell:
  curve_dev = RMS over the 1,000 marks of (Qdlin[10] - pointwise median of Qdlin[8, 9, 11, 12])
  cap_dev   = |capacity[10] - median of capacity[8, 9, 11, 12]|
A cell FAILS if either is above TOL_AH. Thresholds were fixed before the run.
Also prints the size of the real signal (cycle 100 against cycle 10) for scale.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.io import RAW_DIR, dev_cell_files, load_cell  # noqa: E402

TOL_AH = 0.002  # about 0.2 % of the 1.1 Ah nominal capacity
OUT = os.path.join(ROOT, "results", "reference_check.csv")

rows = []
for f in dev_cell_files():
    d = load_cell(os.path.join(RAW_DIR, f))
    cy = {c["cycle_number"]: c for c in d["cycle_data"][:120]}
    q = {k: np.asarray(cy[k]["Qdlin"], dtype=float) for k in (8, 9, 10, 11, 12, 100)}
    cap = {k: max(cy[k]["discharge_capacity_in_Ah"]) for k in (8, 9, 10, 11, 12)}
    others = [8, 9, 11, 12]
    curve_dev = float(np.sqrt(np.mean((q[10] - np.median([q[k] for k in others], axis=0)) ** 2)))
    cap_dev = float(abs(cap[10] - np.median([cap[k] for k in others])))
    signal = float(np.sqrt(np.mean((q[100] - q[10]) ** 2)))
    rows.append({"cell": f[:-4], "curve_dev_ah": round(curve_dev, 6), "cap_dev_ah": round(cap_dev, 6),
                 "signal_100_vs_10_rms_ah": round(signal, 6),
                 "qdlin10_finite": bool(np.all(np.isfinite(q[10]))),
                 "qdlin10_max_ah": round(float(q[10].max()), 4),
                 "pass": bool(curve_dev <= TOL_AH and cap_dev <= TOL_AH and np.all(np.isfinite(q[10])))})
    del d

with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

cd = np.array([r["curve_dev_ah"] for r in rows]); kd = np.array([r["cap_dev_ah"] for r in rows])
sg = np.array([r["signal_100_vs_10_rms_ah"] for r in rows])
print(f"cells {len(rows)}  tolerance {TOL_AH} Ah")
print(f"curve_dev  min {cd.min():.5f} median {np.median(cd):.5f} max {cd.max():.5f}")
print(f"cap_dev    min {kd.min():.5f} median {np.median(kd):.5f} max {kd.max():.5f}")
print(f"signal (cycle 100 vs 10, RMS) min {sg.min():.5f} median {np.median(sg):.5f} max {sg.max():.5f}")
print("worst 5 by curve_dev:", [(r["cell"], r["curve_dev_ah"]) for r in sorted(rows, key=lambda r: -r["curve_dev_ah"])[:5]])
print("worst 5 by cap_dev:  ", [(r["cell"], r["cap_dev_ah"]) for r in sorted(rows, key=lambda r: -r["cap_dev_ah"])[:5]])
fails = [r for r in rows if not r["pass"]]
print("FAILS:", len(fails))
for r in fails:
    print("  ", r)
