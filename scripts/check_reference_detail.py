"""B1 follow-up: is cycle 10 an outlier, or is the whole neighbourhood jittery?

For each development cell:
  dev_k    = RMS over the 1,000 marks of (curve k - pointwise median of the other four of cycles 8-12)
  ratio_10 = dev_10 / median(dev_8, dev_9, dev_11, dev_12)   (how unusual cycle 10 is among its neighbours)
  jitter_early / jitter_late = median over cycles 3-28 / 100-125 of
             RMS(curve k - median of curves k-2, k-1, k+1, k+2)   (general cycle-to-cycle jitter)
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.io import RAW_DIR, dev_cell_files, load_cell  # noqa: E402

OUT = os.path.join(ROOT, "results", "reference_check_detail.csv")


def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))


rows = []
for f in dev_cell_files():
    d = load_cell(os.path.join(RAW_DIR, f))
    cy = {c["cycle_number"]: np.asarray(c["Qdlin"], dtype=float) for c in d["cycle_data"][:130]}
    dev = {k: rms(cy[k] - np.median([cy[j] for j in (8, 9, 10, 11, 12) if j != k], axis=0)) for k in (8, 9, 10, 11, 12)}
    others = np.median([dev[k] for k in (8, 9, 11, 12)])

    def roll(k):
        return rms(cy[k] - np.median([cy[j] for j in (k - 2, k - 1, k + 1, k + 2)], axis=0))
    early = float(np.median([roll(k) for k in range(3, 29)]))
    late = float(np.median([roll(k) for k in range(100, 126)])) if 127 in cy else float("nan")
    rows.append({"cell": f[:-4], "batch": int(f[6]), "dev_10_ah": round(dev[10], 6),
                 "dev_neighbours_median_ah": round(float(others), 6),
                 "ratio_10": round(dev[10] / others, 2),
                 "jitter_early_ah": round(early, 6), "jitter_late_ah": round(late, 6)})
    del d
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

import collections
for b in (1, 2):
    r = [x for x in rows if x["batch"] == b]
    for key in ("dev_10_ah", "ratio_10", "jitter_early_ah", "jitter_late_ah"):
        v = np.array([x[key] for x in r], dtype=float); v = v[np.isfinite(v)]
        print(f"batch {b} {key:26s} n {len(v)} min {v.min():.5f} median {np.median(v):.5f} max {v.max():.5f}")
print("cells with ratio_10 > 3 and dev_10 > 0.001 Ah (cycle 10 stands out from its neighbours):")
for x in rows:
    if x["ratio_10"] > 3 and x["dev_10_ah"] > 0.001:
        print("  ", x)
print("cells with ratio_10 > 2:", [(x["cell"], x["ratio_10"], x["dev_10_ah"]) for x in rows if x["ratio_10"] > 2])
print("cells with early jitter > 0.002 Ah:", len([x for x in rows if x["jitter_early_ah"] > 0.002]),
      collections.Counter(x["batch"] for x in rows if x["jitter_early_ah"] > 0.002))
print("  of the 20 absolute fails, jitter early vs late:")
fails = {"b1c41","b2c0","b2c1","b2c2","b2c3","b2c6","b2c17","b2c18","b2c19","b2c20","b2c21","b2c24","b2c25","b2c26","b2c27","b2c28","b2c32","b2c34","b2c40","b2c41"}
for x in rows:
    if x["cell"][5:] in fails:
        print(f"   {x['cell'][5:]:6s} dev10 {x['dev_10_ah']*1000:5.1f}  neighbours {x['dev_neighbours_median_ah']*1000:5.1f}  ratio {x['ratio_10']:5.2f}  jitter early {x['jitter_early_ah']*1000:5.1f}  late {x['jitter_late_ah']*1000:5.1f}  (mAh)")
