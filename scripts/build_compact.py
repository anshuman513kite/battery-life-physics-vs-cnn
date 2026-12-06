"""B2: build the compact development file, one raw cell at a time.

Kept per cycle: the 1,000-point Qdlin curve (float32), the full discharge
capacity (largest discharge capacity in the cycle, trickle included) and the
cycle number. Kept per cell: id, batch, label. No internal resistance.
Every cell is cut at its labelled end of life (cycles after the label are
dropped; if the label lies beyond the record, the whole record is kept).
Raw files are only read.
"""
import os
import resource
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.io import COMPACT, N_MARKS, RAW_DIR, dev_cell_files, dev_labels, load_cell  # noqa: E402

labels = dev_labels()
files = dev_cell_files()
assert len(files) == 84 and len(labels) == 84
qdlin, capacity, cycle, start = [], [], [], [0]
cell_id, batch, label, n_record = [], [], [], []
t0 = time.time()
for f in files:
    name = f[:-4]
    d = load_cell(os.path.join(RAW_DIR, f))
    cy = d["cycle_data"]
    lab = labels[name]
    kept = [c for c in cy if c["cycle_number"] <= lab]
    nums = np.array([c["cycle_number"] for c in kept], dtype=np.int32)
    assert np.array_equal(nums, np.arange(1, len(kept) + 1)), name
    q = np.array([c["Qdlin"] for c in kept], dtype=np.float32)
    assert q.shape == (len(kept), N_MARKS) and np.all(np.isfinite(q)), name
    cap = np.array([max(c["discharge_capacity_in_Ah"]) for c in kept], dtype=np.float64)
    qdlin.append(q); capacity.append(cap); cycle.append(nums)
    start.append(start[-1] + len(kept))
    cell_id.append(name); batch.append(int(name[6])); label.append(lab); n_record.append(len(cy))
    del d, cy, kept
os.makedirs(os.path.dirname(COMPACT), exist_ok=True)
np.savez(COMPACT,
         qdlin=np.concatenate(qdlin), capacity=np.concatenate(capacity), cycle=np.concatenate(cycle),
         start=np.array(start, dtype=np.int64), cell_id=np.array(cell_id), batch=np.array(batch, dtype=np.int8),
         label=np.array(label, dtype=np.int32), n_record=np.array(n_record, dtype=np.int32))
n_keep = np.diff(start)
print(f"cells {len(cell_id)}  cycles kept {start[-1]}  (b1 {n_keep[np.array(batch)==1].sum()}, b2 {n_keep[np.array(batch)==2].sum()})")
print(f"cycles in raw records {sum(n_record)}  dropped after end of life {sum(n_record) - start[-1]}")
print(f"cells whose label is beyond the record: {[c for c, l, n in zip(cell_id, label, n_record) if l > n]}")
print(f"file {COMPACT}: {os.path.getsize(COMPACT):,} bytes")
print(f"build time {time.time() - t0:.0f} s, builder peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
