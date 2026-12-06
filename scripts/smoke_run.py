"""Step 5B smoke run: one fold of the honest exam, training and validation cells only.

At most 3 epochs or 10 minutes, whichever comes first. The test cells of the
fold are never loaded and no score on them is computed. The numbers printed
here show that the loop runs; they are not results.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from projecte.data import Scaler, WindowDataset, honest_cells  # noqa: E402
from projecte.train import train  # noqa: E402

SEED, FOLD = 0, 0
cells = honest_cells(SEED, FOLD)
print(f"honest exam, split seed {SEED}, fold {FOLD}: train {len(cells['train'])} cells, "
      f"validation {len(cells['val'])} cells, test {len(cells['test'])} cells (not loaded)")
t0 = time.time()
tr = WindowDataset.from_files(cells["train"])
va = WindowDataset.from_files(cells["val"])
scaler = Scaler.fit(tr)
print(f"windows: train {len(tr)}, validation {len(va)}; loaded in {time.time() - t0:.1f} s; "
      f"threads {torch.get_num_threads()}")
print(f"target scaling (training cells): mean {float(scaler.stats['y_mean']):.1f}, "
      f"std {float(scaler.stats['y_std']):.1f} cycles")
res = train(tr, va, scaler, os.path.join(ROOT, "runs", "step5b_smoke"), seed=SEED,
            max_epochs=3, max_seconds=600, resume=False)
h = res["history"]
print(f"parameters: {res['n_parameters']}; epochs finished: {len(h)}; stopped by: {res['stopped']}")
if h:
    sec = sum(e["seconds"] for e in h) / len(h)
    print(f"mean seconds per epoch: {sec:.1f}  ({sec / len(tr) * 1e6:.0f} microseconds per training window, validation pass included)")
