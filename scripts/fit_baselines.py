"""Step 6A: fit the three baselines on every run of the Step 6 run list (not the ablation).

For each of the 40 runs (honest 25, easy 5, cross-batch 10) and each baseline
(noskill, capacity, physics), two fits:
  headline:   the run's training windows, exactly those the network trains on (D8);
  side check: training + validation windows (D8 side check, never the headline).
Output, per run: runs/step6_baselines/<run>/preds_test_<model>[_sidecheck].npz with
window_ids and pred_cycles only (UNSCORED), and one line per fit in
runs/step6_baselines/fits.csv (sizes, seconds, fingerprint of the training windows).
A rerun skips fits whose file exists. No score is computed.

The Random Forests are built exactly as decided (500 trees, random_state = split seed,
other settings scikit-learn defaults, so n_jobs=None: one core per fit). Speed comes
from running WORKERS fits side by side in separate processes; this changes no setting.
"""
import os
import sys
import time
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

from projecte.baselines import MODELS, fit_predict, load_baseline_arrays  # noqa: E402
from projecte.runs import run_specs, windows_sha1  # noqa: E402

OUT = os.path.join(ROOT, "runs", "step6_baselines")
WORKERS = 3          # about 1.6 GB per Random Forest fit; 7.6 GB RAM in total
_A = _S = None


def _init():
    global _A, _S
    _A = load_baseline_arrays()
    _S = {s["name"]: s for s in run_specs(ablation=False)}


def _job(job):
    name, model, side = job
    spec = _S[name]
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"preds_test_{model}{'_sidecheck' if side else ''}.npz")
    t0 = time.time()
    te, pred, tr = fit_predict(model, spec, _A, side_check=side)
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, window_ids=te, pred_cycles=pred)
    os.replace(tmp, path)
    return (f"{name},{model},{int(side)},{len(tr)},{windows_sha1(tr)},{len(te)},{windows_sha1(te)},"
            f"{time.time() - t0:.1f},{time.strftime('%Y-%m-%d %H:%M:%S')}")


def main():
    os.makedirs(OUT, exist_ok=True)
    specs = run_specs(ablation=False)
    jobs = [(s["name"], m, side) for side in (False, True) for s in specs for m in MODELS
            if not os.path.exists(os.path.join(OUT, s["name"], f"preds_test_{m}{'_sidecheck' if side else ''}.npz"))]
    jobs.sort(key=lambda j: j[1] == "noskill")   # slow Random Forest fits first
    log = os.path.join(OUT, "fits.csv")
    if not os.path.exists(log):
        with open(log, "w") as fh:
            fh.write("run,model,side_check,n_train_windows,train_windows_sha1,n_test_windows,test_windows_sha1,seconds,finished\n")
    print(f"pid {os.getpid()}; {len(jobs)} fits to do of {len(specs) * len(MODELS) * 2}; workers {WORKERS}", flush=True)
    t0 = time.time()
    with get_context("fork").Pool(WORKERS, initializer=_init) as pool:
        for i, line in enumerate(pool.imap_unordered(_job, jobs), 1):
            with open(log, "a") as fh:
                fh.write(line + "\n")
            print(f"{i}/{len(jobs)} {line}  (elapsed {time.time() - t0:.0f} s)", flush=True)
    print("all baseline fits finished", flush=True)


if __name__ == "__main__":
    main()
