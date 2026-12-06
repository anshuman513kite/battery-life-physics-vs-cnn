"""Step 6A launcher: all 65 network runs, one after another (D9, D10, D12, D13).

Start it detached so it survives the session ending:
    mkdir -p runs/step6 && setsid nohup python -I \
        scripts/launch_step6.py > runs/step6/launcher.log 2>&1 < /dev/null &

For each run, runs/step6/<run name>/ holds:
    config.json, log.csv, best.pt, last.pt   (written by projecte.train.train)
    spec.json        the run's cells and window counts
    preds_test.npz   window_ids + predicted remaining cycles of the test windows, UNSCORED
    done.json        written last; its presence means the run is finished
A relaunch skips every run with done.json and resumes an interrupted run from
its last.pt. runs/step6/progress.json holds runs done / total, the last finished
run, the time and the CPU thread count. No score on test windows is computed
here: the test windows are loaded only after training ends, and only their
predictions are written.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from projecte.data import Scaler, WindowDataset  # noqa: E402
from projecte.runs import run_specs, spec_summary  # noqa: E402
from projecte.train import build_model, predict, train  # noqa: E402

RUNS_DIR = os.path.join(ROOT, "runs", "step6")
THREADS = 4          # the laptop has 4 physical cores (8 logical); same as the Step 5B smoke run
SETTINGS = {"max_epochs": 100, "patience": 10, "lr": 1e-3, "batch_size": 256, "weight_decay": 1e-4}  # D12


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def is_done(out_dir):
    return os.path.exists(os.path.join(out_dir, "done.json"))


def run_one(spec, out_dir, settings=SETTINGS, quiet=False):
    """Train one network on the spec's training windows, then write test predictions (unscored)."""
    os.makedirs(out_dir, exist_ok=True)
    _write_json(os.path.join(out_dir, "spec.json"), spec_summary(spec))
    t0 = time.time()
    up = spec["use_physics"]
    tr = WindowDataset.from_files(spec["train_cells"], window_ids=spec["train_windows"], use_physics=up)
    va = WindowDataset.from_files(spec["val_cells"], window_ids=spec["val_windows"], use_physics=up)
    assert np.array_equal(tr.window_ids, spec["train_windows"]) and np.array_equal(va.window_ids, spec["val_windows"])
    scaler = Scaler.fit(tr)
    res = train(tr, va, scaler, out_dir, seed=spec["seed"], resume=True, quiet=quiet,
                split_by_cell=spec["split_by_cell"], use_physics=up, **settings)
    del tr, va
    # test windows: loaded only now, after training has ended
    te = WindowDataset.from_files(spec["test_cells"], window_ids=spec["test_windows"], use_physics=up)
    te.set_scaler(scaler)
    model = build_model(up)
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), weights_only=False)["model"])
    pred = predict(model, te)
    tmp = os.path.join(out_dir, "preds_test.tmp.npz")
    np.savez(tmp, window_ids=te.window_ids, pred_cycles=pred)
    os.replace(tmp, os.path.join(out_dir, "preds_test.npz"))
    done = {"run": spec["name"], "best_epoch": res["best_epoch"], "epochs": len(res["history"]),
            "stopped": res["stopped"], "best_val_loss_scaled": res["best_val"],
            "n_parameters": res["n_parameters"], "threads": torch.get_num_threads(),
            "seconds_this_launch": round(time.time() - t0, 1),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    _write_json(os.path.join(out_dir, "done.json"), done)
    return done


def run_all(specs, runs_dir=RUNS_DIR, run_fn=run_one, threads=THREADS):
    torch.set_num_threads(threads)
    os.makedirs(runs_dir, exist_ok=True)
    progress = os.path.join(runs_dir, "progress.json")
    total = len(specs)
    state = {"total": total, "threads": torch.get_num_threads(), "pid": os.getpid(),
             "started": time.strftime("%Y-%m-%d %H:%M:%S"), "last_finished": None,
             "last_finished_time": None}

    def done_count():
        return sum(is_done(os.path.join(runs_dir, s["name"])) for s in specs)

    ran = []
    for spec in specs:
        out = os.path.join(runs_dir, spec["name"])
        if is_done(out):
            continue
        _write_json(progress, dict(state, done=done_count(), current=spec["name"],
                                   updated=time.strftime("%Y-%m-%d %H:%M:%S")))
        print(f"=== {spec['name']} ({done_count() + 1}/{total}) train {len(spec['train_windows'])} "
              f"val {len(spec['val_windows'])} windows; threads {torch.get_num_threads()}", flush=True)
        run_fn(spec, out)
        ran.append(spec["name"])
        state.update(last_finished=spec["name"], last_finished_time=time.strftime("%Y-%m-%d %H:%M:%S"))
    _write_json(progress, dict(state, done=done_count(), current=None,
                               updated=time.strftime("%Y-%m-%d %H:%M:%S")))
    return ran


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="run names (default: all 65)")
    args = ap.parse_args()
    specs = run_specs()
    if args.only:
        specs = [s for s in specs if s["name"] in args.only]
    os.makedirs(RUNS_DIR, exist_ok=True)
    lock = os.path.join(RUNS_DIR, "launcher.pid")
    if os.path.exists(lock):
        pid = int(open(lock).read().strip() or 0)
        try:
            os.kill(pid, 0)
            sys.exit(f"another launcher (pid {pid}) is running")
        except (ProcessLookupError, ValueError):
            pass
    with open(lock, "w") as fh:
        fh.write(str(os.getpid()))
    print(f"launcher pid {os.getpid()}; {len(specs)} runs; threads {THREADS}; settings {SETTINGS}", flush=True)
    try:
        run_all(specs)
    finally:
        os.remove(lock)
    print("all runs finished", flush=True)


if __name__ == "__main__":
    main()
