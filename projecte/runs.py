"""The Step 6 run list (decisions D8, D9, D10, D13; Ansh, 16 Nov 2026).

One function, `run_specs()`, defines every run: its training, validation and test
windows. The network launcher AND the baselines read this same list, so every
model of a run trains on the same windows (D8).

Runs (65 network runs; the baselines use the first 40):
- honest_s{seed}_f{fold}   5 seeds x 5 folds. test = fold; validation = the next
                           fold of whole cells (as in Step 5B); train = the other 3.
- easy_s{seed}             5 seeds. test = splits/easy_seed{seed}.npz; validation =
                           EASY_VAL_SHARE of the remaining windows, drawn with the split
                           seed (D13: the one disclosed exception to split-by-cell).
- cross_{b1tob2|b2tob1}_s{seed}  5 seeds x 2 directions. test = the whole other batch;
                           validation = CROSS_VAL_SHARE of the training batch's cells,
                           whole cells, drawn with the split seed (D13).
- ablation_honest_s{seed}_f{fold}  the honest runs again, network without the five
                           physics numbers (D10).
The weight seed of every run equals its split seed (D9).

Only cell names, window numbers and batch numbers are read here. No curve,
capacity, physics number, target or flag is read.
"""
import json
import os

import numpy as np

from .data import honest_cells
from .io import COMPACT, DEV_RE, ROOT, WINDOWS, SealedBatchError
from .splits import N_FOLDS, SEEDS

EASY_VAL_SHARE = 0.2    # Step 6A default (D13 sets "held-out windows", not the share); disclosed
CROSS_VAL_SHARE = 0.2   # D13: "about 20%"
DIRECTIONS = {"b1tob2": (1, 2), "b2tob1": (2, 1)}


def window_index(windows_path=WINDOWS, compact_path=COMPACT):
    """(cell name per window, batch per window). Reads two small arrays only."""
    with np.load(windows_path, allow_pickle=False) as z:
        cell_idx, batch = z["cell_idx"], z["batch"]
    with np.load(compact_path, allow_pickle=False) as z:
        names = z["cell_id"]
    cell = names[cell_idx].astype(str)
    for c in np.unique(cell):
        if not DEV_RE.match(c):
            raise SealedBatchError(f"{c}: only batch 1 and 2 cells may appear")
    return cell, batch


def _cells_of(cell, ids):
    return sorted(set(cell[ids].tolist()))


def _spec(name, exam, seed, fold, direction, use_physics, cell, tr, va, te, split_by_cell):
    tr, va, te = (np.sort(np.asarray(x, dtype=np.int64)) for x in (tr, va, te))
    return {"name": name, "exam": exam, "seed": seed, "fold": fold, "direction": direction,
            "use_physics": use_physics, "split_by_cell": split_by_cell,
            "train_cells": _cells_of(cell, tr), "val_cells": _cells_of(cell, va),
            "test_cells": _cells_of(cell, te),
            "train_windows": tr, "val_windows": va, "test_windows": te}


def run_specs(splits_dir=None, windows_path=WINDOWS, compact_path=COMPACT, ablation=True):
    """The ordered list of runs. Deterministic."""
    splits_dir = splits_dir or os.path.join(ROOT, "splits")
    cell, batch = window_index(windows_path, compact_path)
    n = len(cell)
    allw = np.arange(n)
    specs = []

    def by_cells(cells):
        return allw[np.isin(cell, list(cells))]

    honest = []
    for s in SEEDS:
        for f in range(N_FOLDS):
            c = honest_cells(s, f, splits_dir)
            honest.append(_spec(f"honest_s{s}_f{f}", "honest", s, f, None, True, cell,
                                by_cells(c["train"]), by_cells(c["val"]), by_cells(c["test"]), True))
    specs += honest

    for s in SEEDS:
        with np.load(os.path.join(splits_dir, f"easy_seed{s}.npz"), allow_pickle=False) as z:
            te = z["test_idx"].astype(np.int64)
            assert int(z["n_windows"]) == n
        rest = np.setdiff1d(allw, te)
        rng = np.random.default_rng([s, 6, 1])
        va = rest[rng.permutation(len(rest))[:int(round(EASY_VAL_SHARE * len(rest)))]]
        tr = np.setdiff1d(rest, va)
        specs.append(_spec(f"easy_s{s}", "easy", s, None, None, True, cell, tr, va, te, False))

    with open(os.path.join(splits_dir, "cross_batch.json")) as fh:
        cb = json.load(fh)
    for s in SEEDS:
        for d, (b_tr, b_te) in DIRECTIONS.items():
            key = f"train_b{b_tr}_test_b{b_te}"
            train_cells = np.array(sorted(cb[key]["train"]))
            rng = np.random.default_rng([s, 6, 2, b_tr])
            n_val = int(round(CROSS_VAL_SHARE * len(train_cells)))
            val_cells = sorted(train_cells[rng.permutation(len(train_cells))[:n_val]].tolist())
            tr_cells = sorted(set(train_cells.tolist()) - set(val_cells))
            specs.append(_spec(f"cross_{d}_s{s}", "cross", s, None, d, True, cell,
                               by_cells(tr_cells), by_cells(val_cells), by_cells(cb[key]["test"]), True))

    if ablation:
        for h in honest:
            a = dict(h, name="ablation_" + h["name"], exam="honest_ablation", use_physics=False)
            specs.append(a)
    return specs


def windows_sha1(ids):
    """Fingerprint of a window list, to check later that two models used the same windows."""
    import hashlib
    return hashlib.sha1(np.sort(np.asarray(ids, dtype=np.int64)).tobytes()).hexdigest()


def spec_summary(spec):
    """JSON-safe description of a run (window lists as counts and fingerprints)."""
    out = {k: v for k, v in spec.items() if not k.endswith("_windows")}
    for k in ("train_windows", "val_windows", "test_windows"):
        out[f"n_{k}"] = int(len(spec[k]))
        out[f"{k}_sha1"] = windows_sha1(spec[k])
    return out
