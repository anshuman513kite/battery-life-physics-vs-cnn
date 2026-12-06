"""Training loop for the deep network (Step 5B). CPU only.

- Loss: mean absolute error on the scaled target (default; OPEN QUESTION).
- Fixed seeds: the seed sets the starting weights; the window order of epoch e
  is drawn from (seed, e), so a resumed run repeats the same order.
- Early stopping on the validation cells: stop when the validation loss has
  not improved for `patience` epochs; the best weights are kept in best.pt.
- After every epoch: one line appended to log.csv (flushed to disk) and the
  full state written to last.pt (written to a temporary file, then renamed),
  so a crash loses at most the epoch in progress. `resume=True` continues
  from last.pt.
- No test cell is ever passed in: the function takes a training and a
  validation dataset only, and refuses a scaler not fitted on the training cells.
- Step 6A: `split_by_cell=False` is used by the easy exam only (D13: validation =
  held-out windows of the training cells); then windows, not cells, must not be
  shared. `use_physics=False` builds the D10 ablation network (extras = the 10
  capacity values only). Test predictions are made afterwards by `predict`.
"""
import json
import os
import time

import numpy as np
import torch
from torch import nn

from .data import N_CURVES, N_EXTRA
from .model import CurveCNN, count_parameters

LOG_HEADER = "epoch,train_loss,val_loss,train_mae_cycles,val_mae_cycles,seconds\n"


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)


def _save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, ds, batch_size=1024):
    """Mean absolute error on the scaled target, over all windows of `ds`."""
    model.eval()
    total = 0.0
    for a in range(0, len(ds), batch_size):
        x, e, y = ds[torch.arange(a, min(a + batch_size, len(ds)))]
        total += (model(x, e) - y).abs().sum().item()
    return total / len(ds)


@torch.no_grad()
def predict(model, ds, batch_size=1024):
    """Predicted remaining cycles (unscaled) for every window of `ds`, in order. No score."""
    model.eval()
    s = ds.scaler
    out = []
    for a in range(0, len(ds), batch_size):
        x, e, _ = ds[torch.arange(a, min(a + batch_size, len(ds)))]
        out.append(model(x, e))
    pred = torch.cat(out).double().numpy() if out else np.zeros(0)
    return pred * float(s.stats["y_std"]) + float(s.stats["y_mean"])


def build_model(use_physics=True):
    return CurveCNN(n_extra=N_EXTRA if use_physics else N_CURVES)


def train(train_ds, val_ds, scaler, out_dir, seed=0, max_epochs=100, patience=10, lr=1e-3,
          batch_size=256, weight_decay=1e-4, max_seconds=None, resume=True, quiet=False,
          split_by_cell=True, use_physics=True):
    """Train one network. Returns a dict with the per-epoch history."""
    assert scaler.cells == train_ds.cells, "the scaler must be fitted on the training cells"
    if split_by_cell:
        assert not set(train_ds.cells) & set(val_ds.cells), "a cell is in both training and validation"
    else:   # easy exam: cells are shared on purpose, windows must not be
        assert not set(train_ds.window_ids.tolist()) & set(val_ds.window_ids.tolist()), \
            "a window is in both training and validation"
    assert train_ds.use_physics == val_ds.use_physics == use_physics, "datasets do not match use_physics"
    train_ds.set_scaler(scaler)
    val_ds.set_scaler(scaler)
    os.makedirs(out_dir, exist_ok=True)
    last, best, log = (os.path.join(out_dir, f) for f in ("last.pt", "best.pt", "log.csv"))
    config = {"seed": seed, "lr": lr, "batch_size": batch_size, "weight_decay": weight_decay,
              "patience": patience, "train_cells": list(train_ds.cells), "val_cells": list(val_ds.cells),
              "scaler": scaler.state()}
    if not (split_by_cell and use_physics):   # Step 6A keys; absent in Step 5B configs
        config.update({"split_by_cell": split_by_cell, "use_physics": use_physics,
                       "n_train_windows": len(train_ds), "n_val_windows": len(val_ds)})

    torch.set_num_threads(max(1, torch.get_num_threads()))
    set_seed(seed)
    model = build_model(use_physics)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.L1Loss()
    state = {"epoch": 0, "best_val": float("inf"), "best_epoch": 0, "history": []}
    if resume and os.path.exists(last):
        ck = torch.load(last, weights_only=False)
        assert ck["config"] == config, "last.pt belongs to a different run"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
    else:
        with open(log, "w") as fh:
            fh.write(LOG_HEADER)
        with open(os.path.join(out_dir, "config.json"), "w") as fh:
            json.dump(config, fh, indent=1)

    y_std = float(scaler.stats["y_std"])
    start = time.time()
    stopped = "max_epochs"
    n = len(train_ds)
    while state["epoch"] < max_epochs:
        if state["epoch"] - state["best_epoch"] >= patience:
            stopped = "early_stopping"
            break
        epoch = state["epoch"] + 1
        t0 = time.time()
        order = torch.as_tensor(np.random.default_rng([seed, epoch]).permutation(n))
        model.train()
        total, out_of_time = 0.0, False
        for a in range(0, n, batch_size):
            idx = order[a:a + batch_size]
            x, e, y = train_ds[idx]
            loss = loss_fn(model(x, e), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            if max_seconds is not None and time.time() - start > max_seconds:
                out_of_time = True
                break
        if out_of_time:            # the unfinished epoch is not logged and not saved
            stopped = "time_limit"
            break
        tr = total / n
        va = evaluate(model, val_ds)
        sec = time.time() - t0
        state["epoch"] = epoch
        state["history"].append({"epoch": epoch, "train_loss": tr, "val_loss": va,
                                 "train_mae_cycles": tr * y_std, "val_mae_cycles": va * y_std, "seconds": sec})
        if va < state["best_val"]:
            state["best_val"], state["best_epoch"] = va, epoch
            _save({"model": model.state_dict(), "epoch": epoch, "config": config}, best)
        _save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state, "config": config}, last)
        with open(log, "a") as fh:
            fh.write(f"{epoch},{tr:.6f},{va:.6f},{tr * y_std:.2f},{va * y_std:.2f},{sec:.1f}\n")
            fh.flush()
            os.fsync(fh.fileno())
        if not quiet:
            print(f"epoch {epoch}: train loss {tr:.4f} ({tr * y_std:.1f} cycles)  "
                  f"val loss {va:.4f} ({va * y_std:.1f} cycles)  {sec:.1f} s", flush=True)
    return {"history": state["history"], "best_epoch": state["best_epoch"], "best_val": state["best_val"],
            "stopped": stopped, "n_parameters": count_parameters(model), "model": model}
