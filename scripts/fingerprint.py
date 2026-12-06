"""B8: how different do the two batches look at the same remaining life?

For each cell, take the window whose target equals R (R = 400, 200, 100 cycles
remaining) and summarise each physics number by batch: median and quartiles.
Also a rough separation score: (median b1 - median b2) / pooled quartile range.
-> results/fingerprint_by_batch.csv
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.io import WINDOWS  # noqa: E402

with np.load(WINDOWS, allow_pickle=False) as z:
    w = {k: z[k] for k in z.files}
names = [str(n) for n in w["physics_names"]]
rows = []
for R in (400, 200, 100):
    m = w["target"] == R
    for j, name in enumerate(names):
        stats = {}
        for b in (1, 2):
            v = w["physics"][m & (w["batch"] == b), j]
            stats[b] = (len(v), np.percentile(v, 25), np.median(v), np.percentile(v, 75))
        pooled = ((stats[1][3] - stats[1][1]) + (stats[2][3] - stats[2][1])) / 2
        sep = (stats[1][2] - stats[2][2]) / pooled
        # share of batch 1 cells lying outside batch 2's full range
        v1 = w["physics"][m & (w["batch"] == 1), j]; v2 = w["physics"][m & (w["batch"] == 2), j]
        overlap = float(np.mean((v1 >= v2.min()) & (v1 <= v2.max())))
        rows.append({"remaining": R, "number": name, "n_b1": stats[1][0], "n_b2": stats[2][0],
                     "b1_q25": stats[1][1], "b1_median": stats[1][2], "b1_q75": stats[1][3],
                     "b2_q25": stats[2][1], "b2_median": stats[2][2], "b2_q75": stats[2][3],
                     "separation": sep, "share_b1_inside_b2_range": overlap})
with open(os.path.join(ROOT, "results", "fingerprint_by_batch.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
fmt = {"capacity_now": "{:.4f}", "fade_rate": "{:.6f}", "spread": "{:.2f}", "largest_drop": "{:.4f}", "spread_growth": "{:.5f}"}
print("remaining | number | n b1/b2 | batch 1 median (q25, q75) | batch 2 median (q25, q75) | separation | b1 inside b2 range")
for r in rows:
    f = fmt[r["number"]]
    print(f"{r['remaining']:>4} | {r['number']:13s} | {r['n_b1']}/{r['n_b2']} | "
          f"{f.format(r['b1_median'])} ({f.format(r['b1_q25'])}, {f.format(r['b1_q75'])}) | "
          f"{f.format(r['b2_median'])} ({f.format(r['b2_q25'])}, {f.format(r['b2_q75'])}) | {r['separation']:+.2f} | {100 * r['share_b1_inside_b2_range']:.0f}%")
# the cycle number t itself at matched remaining life (not a model input; shown for context)
for R in (400, 200, 100):
    m = w["target"] == R
    print(f"cycle t at {R} remaining: b1 median {np.median(w['t'][m & (w['batch'] == 1)]):.0f}, b2 median {np.median(w['t'][m & (w['batch'] == 2)]):.0f}")
