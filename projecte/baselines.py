"""The three baselines of Step 2 and its addendum (Step 6A).

Definitions (STUDY_GUIDE.md, Step 2 table and the addendum's nesting table):
- M1 No-skill: "Always answers the average remaining life of the training data".
- M2 Capacity only: "Today's capacity and how fast it is falling" (Step 2);
  inputs "The 10 capacity values in the window" (addendum).
- M3 Physics numbers: "About five numbers ... fed to a Random Forest" (Step 2);
  inputs "The five numbers below" (addendum).

Learners decided by Ansh (16 Nov 2026, scoring plan amendment 1): M2 and M3 both use
RandomForestRegressor(n_estimators=500, random_state=split seed), other settings
scikit-learn defaults, so they differ only in their inputs (nesting rule).

Training windows (D8): exactly the training windows of the run in
projecte/runs.py, the same ones the network trains on. The side check
(`side_check=True`) adds the run's validation windows; it is never the headline.
Only `cap_window`, `physics` and `target` are read from the window file.
"""
import numpy as np

from .io import WINDOWS

BASELINE_KEYS = ("cap_window", "physics", "target")
MODELS = ("noskill", "capacity", "physics")
RF_TREES = 500


def baseline_training_windows(spec, side_check=False):
    tr = np.asarray(spec["train_windows"], dtype=np.int64)
    if side_check:
        tr = np.union1d(tr, np.asarray(spec["val_windows"], dtype=np.int64))
    return tr


def load_baseline_arrays(windows_path=WINDOWS):
    with np.load(windows_path, allow_pickle=False) as z:
        return {k: z[k] for k in BASELINE_KEYS}


def inputs(model, arrays):
    if model == "capacity":
        return arrays["cap_window"].astype(np.float64)
    if model == "physics":
        return arrays["physics"].astype(np.float64)
    raise ValueError(model)


class NoSkill:
    """M1: the mean remaining cycles of the training windows."""

    def fit(self, x, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.mean_)


def make_learner(model, seed):
    if model == "noskill":
        return NoSkill()
    if model in ("capacity", "physics"):
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=RF_TREES, random_state=seed)
    raise ValueError(model)


def fit_predict(model, spec, arrays, side_check=False):
    """Fit one baseline on the run's training windows; return test predictions (unscored)."""
    tr = baseline_training_windows(spec, side_check)
    te = np.asarray(spec["test_windows"], dtype=np.int64)
    assert not np.intersect1d(tr, te).size, "a test window is in the baseline's training set"
    learner = make_learner(model, spec["seed"])
    x = np.zeros((len(arrays["target"]), 0)) if model == "noskill" else inputs(model, arrays)
    learner.fit(x[tr], arrays["target"][tr].astype(np.float64))
    return te, learner.predict(x[te]), tr
