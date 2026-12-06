"""B5 (rebuilt in Step 4C): write the easy, honest and cross-batch splits to splits/ (fixed seeds 0-4).

Same method and seeds as Step 4. Cells excluded by a recorded decision
(config/v0_1_excluded_cells.json) are left out before any split is made.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.io import WINDOWS  # noqa: E402
from projecte.splits import SEEDS, cross_batch, easy_split, honest_folds  # noqa: E402
from projecte.validity import excluded_cells  # noqa: E402

OUT = os.path.join(ROOT, "splits")
os.makedirs(OUT, exist_ok=True)
with np.load(WINDOWS, allow_pickle=False) as z:
    n_windows = len(z["t"])
with np.load(os.path.join(ROOT, "data", "compact", "dev_compact.npz"), allow_pickle=False) as z:
    cell_id, batch = z["cell_id"], z["batch"]
excl = excluded_cells()
keep = np.array([str(c) not in excl for c in cell_id])
cell_id, batch = cell_id[keep], batch[keep]
print(f"cells excluded by decision: {sorted(excl)}; cells split: {len(cell_id)}")

for s in SEEDS:
    test = easy_split(n_windows, s)
    np.savez(os.path.join(OUT, f"easy_seed{s}.npz"), test_idx=test, n_windows=np.array(n_windows))
    folds = honest_folds(cell_id, batch, s)
    with open(os.path.join(OUT, f"honest_seed{s}.json"), "w") as fh:
        json.dump({"seed": s, "folds": folds}, fh, indent=1)
    b = dict(zip(cell_id.tolist(), batch.tolist()))
    print(f"seed {s}: easy test {len(test)} of {n_windows}; honest fold sizes "
          f"{[len(f) for f in folds]} (b1 {[sum(b[c] == 1 for c in f) for f in folds]}, b2 {[sum(b[c] == 2 for c in f) for f in folds]})")
with open(os.path.join(OUT, "cross_batch.json"), "w") as fh:
    json.dump(cross_batch(cell_id, batch), fh, indent=1)
cb = cross_batch(cell_id, batch)
print("cross-batch:", {k: (len(v["train"]), len(v["test"])) for k, v in cb.items()})
