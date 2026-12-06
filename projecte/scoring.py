"""Step 6B scoring helpers. The rules come only from config/scoring_plan.md
(commit 73dd41c) and its Amendment 1 (commit 1475d79).

- Score: MAE in cycles over test windows (window-weighted).
- One score per model, exam and seed. Honest exam: the 5 folds of a seed are pooled.
- Life stage of a test window: r = t / L with L = t + target (the cell's labelled life);
  r < 1/3 early, 1/3 <= r < 2/3 middle, r >= 2/3 late. Computed with integers
  (3t < L, 3t < 2L), so a window exactly on a boundary goes to the later stage, as the
  plan's "<" and ">=" say. Scoring only, never a model input.
- Win rule (Ansh, 16 Nov 2026): d_s = MAE_A,s - MAE_B,s per seed; "clear advantage" only if
  |mean d| > sd of the 5 d (sample sd, n - 1); otherwise "no clear difference"; the
  x/5 seed counts are always given.
"""
import numpy as np

MODELS = ("M1", "M2", "M3", "M4", "M5")
MODEL_NAMES = {
    "M1": "No-skill",
    "M2": "Capacity only (RF)",
    "M3": "Physics numbers (RF)",
    "M4": "CNN",
    "M5": "CNN without physics numbers",
}
BASELINE_FILE = {"M1": "noskill", "M2": "capacity", "M3": "physics"}
STAGES = ("early", "middle", "late")
UNITS = ("honest", "easy", "cross_b1tob2", "cross_b2tob1")
UNIT_MODELS = {"honest": MODELS, "easy": MODELS[:4], "cross_b1tob2": MODELS[:4], "cross_b2tob1": MODELS[:4]}
PAIRS = (("M4", "M3"), ("M4", "M2"), ("M4", "M1"), ("M3", "M2"), ("M2", "M1"))
HONEST_EXTRA_PAIRS = (("M4", "M5"),)
CLEAR = "clear advantage"
NO_CLEAR = "no clear difference"


def pairs_for(unit):
    return PAIRS + (HONEST_EXTRA_PAIRS if unit == "honest" else ())


def life_stage(t, target):
    """0 early, 1 middle, 2 late (thirds of the cell's own labelled life L = t + target)."""
    t = np.asarray(t, dtype=np.int64)
    life = t + np.asarray(target, dtype=np.int64)
    if np.any(life <= 0):
        raise ValueError("labelled life must be positive")
    return np.where(3 * t < life, 0, np.where(3 * t < 2 * life, 1, 2)).astype(np.int8)


def assemble(n_windows, parts):
    """Full-length prediction array, NaN where a window is not a test window of the unit.

    parts: iterable of (window_ids, pred_cycles, expected_test_ids). Every file's window ids
    must equal its run's test windows exactly, and no window may be predicted twice.
    """
    out = np.full(n_windows, np.nan)
    for ids, pred, expected in parts:
        ids = np.asarray(ids, dtype=np.int64)
        expected = np.asarray(expected, dtype=np.int64)
        if not np.array_equal(np.sort(ids), np.sort(expected)) or len(np.unique(ids)) != len(ids):
            raise ValueError("prediction window ids differ from the run's test windows")
        pred = np.asarray(pred, dtype=np.float64)
        if pred.shape != ids.shape or not np.all(np.isfinite(pred)):
            raise ValueError("predictions must be finite, one per test window")
        if np.any(~np.isnan(out[ids])):
            raise ValueError("a window is predicted twice in one unit")
        out[ids] = pred
    return out


def mae(pred_full, target, mask=None):
    """(MAE in cycles, number of windows) over the test windows (non-NaN) inside `mask`."""
    m = ~np.isnan(pred_full)
    if mask is not None:
        m &= np.asarray(mask, dtype=bool)
    n = int(m.sum())
    if n == 0:
        return float("nan"), 0
    return float(np.mean(np.abs(pred_full[m] - np.asarray(target, dtype=np.float64)[m]))), n


def win_rule(mae_a, mae_b, name_a="A", name_b="B"):
    """Paired per seed. Returns mean_d, sd_d (n - 1), seed counts and the verdict."""
    a = np.asarray(mae_a, dtype=np.float64)
    b = np.asarray(mae_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("need the same seeds for both models")
    if np.any(np.isnan(a)) or np.any(np.isnan(b)):
        return {"mean_d": float("nan"), "sd_d": float("nan"), "a_lower": 0, "b_lower": 0,
                "n_seeds": len(a), "verdict": "empty"}
    d = a - b
    mean_d, sd_d = float(np.mean(d)), float(np.std(d, ddof=1))
    if abs(mean_d) > sd_d and mean_d < 0:
        verdict = f"{CLEAR} for {name_a}"
    elif abs(mean_d) > sd_d and mean_d > 0:
        verdict = f"{CLEAR} for {name_b}"
    else:
        verdict = NO_CLEAR
    return {"mean_d": mean_d, "sd_d": sd_d, "a_lower": int(np.sum(a < b)), "b_lower": int(np.sum(b < a)),
            "n_seeds": len(a), "verdict": verdict}


def seeds_text(r, name_a, name_b):
    return f"{name_a} lower {r['a_lower']}/{r['n_seeds']}, {name_b} lower {r['b_lower']}/{r['n_seeds']}"


def mean_sd(x):
    x = np.asarray(x, dtype=np.float64)
    if np.any(np.isnan(x)):
        return float("nan"), float("nan")
    return float(np.mean(x)), float(np.std(x, ddof=1))
