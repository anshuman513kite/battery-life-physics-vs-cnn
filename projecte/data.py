"""Model-side data loading (Step 5B): a Dataset over the Step 4C windows.

What a model input may contain (Step 2 and its addendum):
- the 10 difference curves of the window (cycles t, t-5, ..., t-45), 1,000 marks each;
- the 10 capacity values of the window;
- the five physics numbers.
The answer is `target` (remaining cycles).

What is never read here:
- the evaluation-only file with the per-window markers (Step 4C R4, Step 5A-2);
- the cycle number `t`, the batch number, or any other key of the window file
  outside WINDOW_KEYS;
- any key of the compact file outside COMPACT_KEYS (it holds no resistance).
Only batch 1 and batch 2 cells can be asked for; anything else is refused.

Scaling numbers come from ONE dataset, the training cells (`Scaler.fit`). The
scaler remembers which cells it was fitted on so that this can be checked.
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import COMPACT, DEV_RE, ROOT, WINDOWS, SealedBatchError
from .splits import N_FOLDS
from .windows import MODEL_INPUT_KEYS

# Every key this module reads. `cell_idx` only selects windows by cell;
# `ref_cell_idx` / `ref_curves` are each cell's own reference curve (cycles 6-10).
WINDOW_KEYS = MODEL_INPUT_KEYS + ("target", "cell_idx", "ref_cell_idx", "ref_curves")
COMPACT_KEYS = ("qdlin", "cell_id")
N_CURVES = 10
N_EXTRA = 15   # 10 capacity values + 5 physics numbers


def _read(path, keys):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in keys}


def honest_cells(seed, fold, splits_dir=None):
    """Train / validation / test cell lists for one fold of the honest exam.

    test       = fold `fold` (as written by scripts/make_splits.py);
    validation = the next fold, (fold + 1) % 5: whole cells taken out of the
                 training cells (OPEN QUESTION: which cells, and how many);
    train      = the other three folds.
    Only cell names are read here; no data of any cell is loaded.
    """
    splits_dir = splits_dir or os.path.join(ROOT, "splits")
    with open(os.path.join(splits_dir, f"honest_seed{seed}.json")) as fh:
        folds = json.load(fh)["folds"]
    assert len(folds) == N_FOLDS
    val = (fold + 1) % N_FOLDS
    return {"train": sorted(c for i, f in enumerate(folds) if i not in (fold, val) for c in f),
            "val": sorted(folds[val]),
            "test": sorted(folds[fold])}


class Scaler:
    """Mean and standard deviation of each input group and of the target.

    curves:   one mean and one std over all marks (keeps the shape of a curve);
    capacity: one mean and one std over the capacity values;
    physics:  one mean and one std per physics number;
    target:   one mean and one std of the remaining cycles.
    """

    def __init__(self, stats, cells):
        self.stats = {k: np.asarray(v, dtype=np.float64) for k, v in stats.items()}
        self.cells = tuple(sorted(cells))
        for k in ("curve_std", "cap_std", "phys_std", "y_std"):
            assert np.all(self.stats[k] > 0), k

    @classmethod
    def fit(cls, train_ds):
        c, cap, p, y = (x.double() for x in (train_ds.curves, train_ds.cap, train_ds.physics, train_ds.target))
        stats = {"curve_mean": c.mean(), "curve_std": c.std(),
                 "cap_mean": cap.mean(), "cap_std": cap.std(),
                 "phys_mean": p.mean(0), "phys_std": p.std(0),
                 "y_mean": y.mean(), "y_std": y.std()}
        return cls({k: v.numpy() for k, v in stats.items()}, train_ds.cells)

    def t(self, key):
        return torch.as_tensor(self.stats[key], dtype=torch.float32)

    def state(self):
        return {"stats": {k: v.tolist() for k, v in self.stats.items()}, "cells": list(self.cells)}


class WindowDataset(Dataset):
    """Windows of a given set of cells.

    curves:     (R, 1000) difference curves, one per (cell, cycle) used
    rows:       (W, 10) row of `curves` for each of the 10 cycles of a window
    cap:        (W, 10) capacity values of the window
    physics:    (W, 5)  the five physics numbers
    target:     (W,)    remaining cycles
    cells:      names of the cells these windows belong to
    Items are returned scaled, so a scaler (fitted on training cells) must be set.
    """

    def __init__(self, curves, rows, cap, physics, target, cells, window_ids=None, use_physics=True):
        self.curves = torch.as_tensor(np.asarray(curves), dtype=torch.float32)
        self.rows = torch.as_tensor(np.asarray(rows), dtype=torch.int64)
        self.cap = torch.as_tensor(np.asarray(cap), dtype=torch.float32)
        self.physics = torch.as_tensor(np.asarray(physics), dtype=torch.float32)
        self.target = torch.as_tensor(np.asarray(target), dtype=torch.float32)
        self.cells = tuple(sorted(str(c) for c in cells))
        assert self.rows.shape[1] == N_CURVES and self.cap.shape[1] == N_CURVES
        assert len(self.rows) == len(self.cap) == len(self.physics) == len(self.target)
        # number of each window in the window file (for writing predictions; never a model input)
        self.window_ids = (np.arange(len(self.target)) if window_ids is None
                           else np.asarray(window_ids, dtype=np.int64))
        assert len(self.window_ids) == len(self.target)
        self.use_physics = use_physics   # False: the D10 ablation, extras = 10 capacity values only
        self.scaler = None

    @classmethod
    def from_files(cls, cells, windows_path=WINDOWS, compact_path=COMPACT, window_ids=None, use_physics=True):
        """Windows of `cells`. If `window_ids` is given (easy exam), only those windows,
        which must all belong to `cells`."""
        cells = sorted(set(str(c) for c in cells))
        for c in cells:
            if not DEV_RE.match(c):
                raise SealedBatchError(f"{c}: only batch 1 and 2 cells may be loaded")
        w = _read(windows_path, WINDOW_KEYS)
        comp = _read(compact_path, COMPACT_KEYS)
        number = {str(c): i for i, c in enumerate(comp["cell_id"])}
        wanted = np.array([number[c] for c in cells])
        missing = set(wanted.tolist()) - set(np.unique(w["cell_idx"]).tolist())
        if missing:
            raise ValueError(f"cells without windows: {sorted(comp['cell_id'][sorted(missing)].tolist())}")
        keep = np.isin(w["cell_idx"], wanted)
        if window_ids is not None:
            pick = np.zeros(len(keep), dtype=bool)
            pick[np.asarray(window_ids, dtype=np.int64)] = True
            if np.any(pick & ~keep):
                raise ValueError("a requested window belongs to a cell that was not requested")
            keep = pick
        rows = w["rows"][keep]
        used, first = np.unique(rows, return_index=True)       # compact rows these windows need
        row_cell = np.repeat(w["cell_idx"][keep], N_CURVES)[first]
        ref_of = {int(c): i for i, c in enumerate(w["ref_cell_idx"])}
        ref = w["ref_curves"][[ref_of[int(c)] for c in row_cell]]
        diff = comp["qdlin"][used].astype(np.float64) - ref    # curve minus the cell's own reference
        del comp
        return cls(diff, np.searchsorted(used, rows), w["cap_window"][keep],
                   w["physics"][keep], w["target"][keep], cells,
                   window_ids=np.flatnonzero(keep), use_physics=use_physics)

    def set_scaler(self, scaler):
        self.scaler = scaler
        return self

    def __len__(self):
        return len(self.target)

    def __getitem__(self, i):
        """i: one window number or a 1-D tensor of them.
        Returns (curves [.., 10, 1000], extras [.., 15], target [..]), all scaled.
        With use_physics=False (D10 ablation) extras holds the 10 capacity values only."""
        s = self.scaler
        if s is None:
            raise RuntimeError("no scaler set: fit one on the training cells first")
        x = (self.curves[self.rows[i]] - s.t("curve_mean")) / s.t("curve_std")
        cap = (self.cap[i] - s.t("cap_mean")) / s.t("cap_std")
        y = (self.target[i] - s.t("y_mean")) / s.t("y_std")
        if not self.use_physics:
            return x, cap, y
        phys = (self.physics[i] - s.t("phys_mean")) / s.t("phys_std")
        return x, torch.cat([cap, phys], dim=-1), y
