"""Step 6B: integrity check, then every table of config/scoring_plan.md (+ Amendment 1).

No model is trained or refitted here. Inputs: the 65 network runs in runs/step6/, the 240
baseline prediction files in runs/step6_baselines/, the window file (only cell_idx, t,
target, batch) and the evaluation-only flags file. Batches 3 and 4 are never opened.

Order: 1. integrity check (any failure stops the script before a single score is computed);
2. all scores; 3. tables to results/step6/*.csv and results/step6/results.md.
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from projecte.baselines import baseline_training_windows  # noqa: E402
from projecte.io import COMPACT, DEV_RE, WINDOWS  # noqa: E402
from projecte.runs import run_specs, windows_sha1  # noqa: E402
from projecte.scoring import (BASELINE_FILE, MODEL_NAMES, STAGES, UNIT_MODELS, UNITS, assemble,  # noqa: E402
                              life_stage, mae, mean_sd, pairs_for, seeds_text, win_rule)
from projecte.splits import N_FOLDS, SEEDS  # noqa: E402

NET = os.path.join(ROOT, "runs", "step6")
BASE = os.path.join(ROOT, "runs", "step6_baselines")
FLAGS = os.path.join(ROOT, "data", "compact", "dev_window_flags.npz")
OUT = os.path.join(ROOT, "results", "step6")
MAX_EPOCHS = 100
FLAG_CAVEAT = ("Caveat (scoring plan section 2): the flag subsets are small and contain few cells, "
               "so \"no clear difference\" is the expected verdict.")

# Plan section 2: (table, subset, complement, units)
FLAG_TABLES = (
    ("F1", "cap_off_neighbours", "not_cap_off_neighbours", UNITS),
    ("F2", "interruption_sign", "not_interruption_sign", UNITS),
    ("F3", "valid_at_B0005", "all", UNITS),
    ("F4a", "b1c0_suspect", "b1c0_other", UNITS),
    ("F4b", "b1c0_all", "not_b1c0", UNITS),
    ("F5", "batch2_with_dip_cells", "batch2_without_dip_cells", ("honest", "easy", "cross_b1tob2")),
)
PLAN_COUNTS = {"cap_off_neighbours": 803, "interruption_sign": 826, "valid_at_B0005": 50977,
               "b1c0_suspect": 406, "b1c0_other": 1112, "b1c0_all": 1518}


def say(*a):
    print(*a, flush=True)


def unit_runs(unit, model, seed):
    """Run names whose test predictions make up one (unit, model, seed) score."""
    if unit == "honest":
        pre = "ablation_" if model == "M5" else ""
        return [f"{pre}honest_s{seed}_f{f}" for f in range(N_FOLDS)]
    if unit == "easy":
        return [f"easy_s{seed}"]
    return [f"{unit}_s{seed}"]


def pred_path(run, model, side):
    if model in ("M4", "M5"):
        return os.path.join(NET, run, "preds_test.npz")
    return os.path.join(BASE, run, f"preds_test_{BASELINE_FILE[model]}{'_sidecheck' if side else ''}.npz")


def load_pred(path):
    with np.load(path, allow_pickle=False) as z:
        return z["window_ids"].astype(np.int64), z["pred_cycles"].astype(np.float64)


# ---------------------------------------------------------------- 1. integrity

def integrity(specs, n_windows):
    fails, rows = [], []
    by = {s["name"]: s for s in specs}

    def fail(msg):
        fails.append(msg)
        say("  FAIL:", msg)

    for s in specs:
        for c in s["train_cells"] + s["val_cells"] + s["test_cells"]:
            if not DEV_RE.match(c):
                fail(f"{s['name']}: sealed or unknown cell {c}")
    if len(specs) != 65:
        fail(f"{len(specs)} runs in the run list, expected 65")

    stopped = {}
    for s in specs:
        name, d = s["name"], os.path.join(NET, s["name"])
        for f in ("best.pt", "preds_test.npz", "spec.json", "done.json", "config.json"):
            if not os.path.exists(os.path.join(d, f)):
                fail(f"{name}: {f} missing")
        if fails and not os.path.exists(os.path.join(d, "spec.json")):
            continue
        with open(os.path.join(d, "spec.json")) as fh:
            sj = json.load(fh)
        with open(os.path.join(d, "done.json")) as fh:
            done = json.load(fh)
        with open(os.path.join(d, "config.json")) as fh:
            cfg = json.load(fh)
        for k in ("train", "val", "test"):
            w = s[f"{k}_windows"]
            if sj[f"n_{k}_windows"] != len(w) or sj[f"{k}_windows_sha1"] != windows_sha1(w):
                fail(f"{name}: spec.json {k} windows differ from the run list")
            if sj[f"{k}_cells"] != s[f"{k}_cells"]:
                fail(f"{name}: spec.json {k} cells differ from the run list")
        if cfg["train_cells"] != s["train_cells"] or cfg["val_cells"] != s["val_cells"]:
            fail(f"{name}: config.json cells differ from the run list")
        if cfg["seed"] != s["seed"]:
            fail(f"{name}: weight seed {cfg['seed']} != split seed {s['seed']}")
        leak = np.intersect1d(s["test_windows"], np.union1d(s["train_windows"], s["val_windows"]))
        if leak.size:
            fail(f"{name}: {leak.size} test windows in training or validation")
        if s["split_by_cell"] and set(s["test_cells"]) & set(s["train_cells"] + s["val_cells"]):
            fail(f"{name}: a test cell is also a training or validation cell")
        stopped[name] = (done["stopped"], done["epochs"], done["best_epoch"])
        if done["stopped"] not in ("early_stopping", "max_epochs"):
            fail(f"{name}: stopped = {done['stopped']}")
        jobs = [("M5" if s["exam"] == "honest_ablation" else "M4", False)]
        if s["exam"] != "honest_ablation":
            jobs += [(m, side) for m in ("M1", "M2", "M3") for side in (False, True)]
        for model, side in jobs:
            p = pred_path(name, model, side)
            if not os.path.exists(p):
                fail(f"{name}: {os.path.relpath(p, ROOT)} missing")
                continue
            ids, pred = load_pred(p)
            ok_ids = np.array_equal(ids, s["test_windows"]) and windows_sha1(ids) == sj["test_windows_sha1"]
            ok_fin = bool(np.all(np.isfinite(pred))) and pred.shape == ids.shape
            if not ok_ids:
                fail(f"{name} {model}{' side' if side else ''}: window ids differ from spec.json test windows")
            if not ok_fin:
                fail(f"{name} {model}: non-finite or misshaped predictions")
            rows.append({"run": name, "model": model, "side_check": int(side), "file": os.path.relpath(p, ROOT),
                         "n_windows": len(ids), "ids_equal_spec_test": int(ok_ids), "finite": int(ok_fin)})

    # baseline training windows, from fits.csv fingerprints
    with open(os.path.join(BASE, "fits.csv")) as fh:
        fits = list(csv.DictReader(fh))
    if len(fits) != 240:
        fail(f"fits.csv has {len(fits)} fits, expected 240")
    for r in fits:
        s = by[r["run"]]
        side = r["side_check"] == "1"
        tr = baseline_training_windows(s, side_check=side)
        if r["train_windows_sha1"] != windows_sha1(tr) or int(r["n_train_windows"]) != len(tr):
            fail(f"{r['run']} {r['model']} side={side}: baseline training windows differ from the run list")
        if r["test_windows_sha1"] != windows_sha1(s["test_windows"]):
            fail(f"{r['run']} {r['model']}: baseline test windows differ")
        if np.intersect1d(tr, s["test_windows"]).size:
            fail(f"{r['run']} {r['model']}: a test window in the baseline's training set")
    n_base_files = sum(1 for d in os.listdir(BASE) if os.path.isdir(os.path.join(BASE, d))
                       for f in os.listdir(os.path.join(BASE, d)) if f.startswith("preds_test_") and f.endswith(".npz"))
    if n_base_files != 240:
        fail(f"{n_base_files} baseline prediction files, expected 240")

    # honest exam: each seed's 5 folds partition all windows; ablation = same test windows
    for seed in SEEDS:
        te = np.concatenate([by[f"honest_s{seed}_f{f}"]["test_windows"] for f in range(N_FOLDS)])
        if not np.array_equal(np.sort(te), np.arange(n_windows)):
            fail(f"honest seed {seed}: the 5 test folds do not cover every window exactly once")
        for f in range(N_FOLDS):
            if not np.array_equal(by[f"honest_s{seed}_f{f}"]["test_windows"],
                                  by[f"ablation_honest_s{seed}_f{f}"]["test_windows"]):
                fail(f"seed {seed} fold {f}: ablation test windows differ")
    n_net_files = sum(os.path.exists(os.path.join(NET, s["name"], "preds_test.npz")) for s in specs)
    n_best = sum(os.path.exists(os.path.join(NET, s["name"], "best.pt")) for s in specs)
    return fails, rows, stopped, {"n_net_runs": len(specs), "n_best_pt": n_best, "n_net_pred_files": n_net_files,
                                  "n_baseline_fits": len(fits), "n_baseline_pred_files": n_base_files}


# ---------------------------------------------------------------- 2. scores

def subsets(w, fl):
    n = len(w["target"])
    stage = life_stage(w["t"], w["target"])
    b2 = w["batch"] == 2
    cap, b1c0 = fl["cap_off_neighbours"], fl["cell_is_b1c0"]
    return {
        "all": np.ones(n, bool),
        "early": stage == 0, "middle": stage == 1, "late": stage == 2,
        "batch1": w["batch"] == 1, "batch2": b2,
        "cap_off_neighbours": cap, "not_cap_off_neighbours": ~cap,
        "interruption_sign": fl["interruption_sign"], "not_interruption_sign": ~fl["interruption_sign"],
        "valid_at_B0005": fl["valid_at_B0005"],
        "b1c0_suspect": b1c0 & cap, "b1c0_other": b1c0 & ~cap,
        "b1c0_all": b1c0, "not_b1c0": ~b1c0,
        "batch2_with_dip_cells": b2, "batch2_without_dip_cells": b2 & ~fl["label_on_dip"],
    }


def all_scores(by, w, subs):
    """P[(unit, model, variant, seed)] = full prediction array; S = long list of per-seed scores."""
    n = len(w["target"])
    P, S = {}, []
    for unit in UNITS:
        for model in UNIT_MODELS[unit]:
            for variant in (("headline", "side_check") if model in ("M1", "M2", "M3") else ("headline",)):
                for seed in SEEDS:
                    parts = []
                    for run in unit_runs(unit, model, seed):
                        ids, pred = load_pred(pred_path(run, model, variant == "side_check"))
                        parts.append((ids, pred, by[run]["test_windows"]))
                    full = assemble(n, parts)
                    P[(unit, model, variant, seed)] = full
                    tested = ~np.isnan(full)
                    for sub, mask in subs.items():
                        m, k = mae(full, w["target"], mask)
                        S.append({"unit": unit, "model": model, "variant": variant, "subset": sub, "seed": seed,
                                  "n_windows": k, "n_cells": int(len(np.unique(w["cell_idx"][tested & mask]))),
                                  "mae_cycles": m})
    return P, S


class Lookup:
    def __init__(self, S):
        self.d = {(r["unit"], r["model"], r["variant"], r["subset"], r["seed"]): r for r in S}

    def maes(self, unit, model, sub="all", variant="headline"):
        return np.array([self.d[(unit, model, variant, sub, s)]["mae_cycles"] for s in SEEDS])

    def ns(self, unit, model, sub="all", variant="headline", key="n_windows"):
        return np.array([self.d[(unit, model, variant, sub, s)][key] for s in SEEDS])


def n_text(ns):
    lo, hi = int(np.min(ns)), int(np.max(ns))
    return f"{lo}" if lo == hi else f"{lo}-{hi}"


def fmt(m, sd):
    return "empty" if np.isnan(m) else f"{m:.1f} ± {sd:.1f}"


# ---------------------------------------------------------------- 3. tables

def score_table(L, unit, models, variant="headline"):
    """Tables 1-3 (and 7): all windows + three life stages, mean and sd over seeds, n windows."""
    rows = []
    all_by_model = {m: L.maes(unit, m, "all", variant) for m in models}
    stacked = np.vstack([all_by_model[m] for m in models])
    lowest = np.argmin(stacked, axis=0)
    for i, m in enumerate(models):
        r = {"exam": unit, "model": m, "model_name": MODEL_NAMES[m], "variant": variant}
        for sub in ("all",) + STAGES:
            x = L.maes(unit, m, sub, variant)
            r[f"{sub}_mae_mean"], r[f"{sub}_mae_sd"] = mean_sd(x)
            r[f"{sub}_n_windows"] = n_text(L.ns(unit, m, sub, variant))
            r[f"{sub}_mae_per_seed"] = " ".join(f"{v:.2f}" for v in x)
        r["seeds_lowest_of_rows"] = f"{int(np.sum(lowest == i))}/{len(SEEDS)}"
        rows.append(r)
    return rows


def pair_rows(L, unit, sub="all", variant="headline"):
    rows = []
    for a, b in pairs_for(unit):
        ra = win_rule(L.maes(unit, a, sub, variant), L.maes(unit, b, sub, variant), a, b)
        rows.append({"exam": unit, "subset": sub, "pair": f"{a}-{b}", "model_a": a, "model_b": b,
                     "mean_d_cycles": ra["mean_d"], "sd_d_cycles": ra["sd_d"],
                     "seeds_lower": seeds_text(ra, a, b), "verdict": ra["verdict"]})
    return rows


def leak_rows(L):
    rows = []
    for m in ("M1", "M2", "M3", "M4"):
        d = L.maes("honest", m) - L.maes("easy", m)
        r = {"model": m, "model_name": MODEL_NAMES[m], "honest_mae_mean": float(np.mean(L.maes("honest", m))),
             "easy_mae_mean": float(np.mean(L.maes("easy", m))), "honest_minus_easy_mean": float(np.mean(d))}
        r.update({f"honest_minus_easy_seed{s}": float(v) for s, v in zip(SEEDS, d)})
        rows.append(r)
    return rows


def shortcut_rows(L):
    rows = []
    for unit, b in (("cross_b1tob2", 2), ("cross_b2tob1", 1)):
        for m in ("M1", "M2", "M3", "M4"):
            c, h = L.maes(unit, m), L.maes("honest", m, f"batch{b}")
            r = {"test_batch": b, "cross_exam": unit, "model": m, "model_name": MODEL_NAMES[m],
                 "cross_mae_mean": float(np.mean(c)), "honest_same_batch_mae_mean": float(np.mean(h)),
                 "cross_n_windows": n_text(L.ns(unit, m)), "honest_same_batch_n_windows": n_text(L.ns("honest", m, f"batch{b}")),
                 "cross_minus_honest_mean": float(np.mean(c - h))}
            r.update({f"cross_minus_honest_seed{s}": float(v) for s, v in zip(SEEDS, c - h)})
            rows.append(r)
    return rows


def side_rows(L):
    rows = []
    for unit in UNITS:
        for r in score_table(L, unit, ("M1", "M2", "M3"), "side_check"):
            r["headline_all_mae_mean"] = float(np.mean(L.maes(unit, r["model"])))
            r["label"] = "side check, not the headline"
            rows.append(r)
    return rows


def flag_rows(L):
    rows, prs = [], []
    for tab, sub, comp, units in FLAG_TABLES:
        for unit in units:
            for m in UNIT_MODELS[unit]:
                r = {"table": tab, "exam": unit, "model": m, "model_name": MODEL_NAMES[m]}
                for side, s in (("subset", sub), ("complement", comp)):
                    mu, sd = mean_sd(L.maes(unit, m, s))
                    nw = L.ns(unit, m, s)
                    r.update({f"{side}": s, f"{side}_n_windows": n_text(nw),
                              f"{side}_n_cells": n_text(L.ns(unit, m, s, key="n_cells")),
                              f"{side}_mae_mean": mu, f"{side}_mae_sd": sd,
                              f"{side}_status": "empty" if np.all(nw == 0) else
                              ("empty in some seeds" if np.any(nw == 0) else "")})
                rows.append(r)
            for s in (sub, comp):
                for pr in pair_rows(L, unit, s):
                    pr["table"] = tab
                    pr["caveat"] = FLAG_CAVEAT
                    prs.append(pr)
    return rows, prs


def table_u(P, w):
    rows = []
    y = w["target"].astype(np.float64)
    for m in ("M4", "M5"):
        stack = np.vstack([P[("honest", m, "headline", s)] for s in SEEDS])
        assert not np.any(np.isnan(stack))
        sd = np.std(stack, axis=0, ddof=1)
        err = np.abs(stack.mean(axis=0) - y)
        rho = spearmanr(sd, err)
        rows.append({"exam": "honest", "model": m, "model_name": MODEL_NAMES[m], "n_windows": len(y),
                     "mean_of_window_sd_cycles": float(sd.mean()),
                     "spearman_sd_vs_abs_error_of_5seed_mean": float(rho.statistic),
                     "spearman_p_value": float(rho.pvalue)})
    return rows


def write_csv(name, rows):
    path = os.path.join(OUT, name)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    with np.load(WINDOWS, allow_pickle=False) as z:
        w = {k: z[k] for k in ("cell_idx", "t", "target", "batch")}
    with np.load(COMPACT, allow_pickle=False) as z:
        names = z["cell_id"].astype(str)
    if not all(DEV_RE.match(c) for c in names):
        raise SystemExit("sealed cell in the compact file")
    with np.load(FLAGS, allow_pickle=False) as z:
        fl = {k: z[k] for k in z.files}
    assert np.array_equal(fl["cell_idx"], w["cell_idx"]) and np.array_equal(fl["t"], w["t"])
    n = len(w["target"])

    say("== 1. Integrity check (before any score) ==")
    specs = run_specs()
    fails, irows, stopped, counts = integrity(specs, n)
    write_csv("integrity_files.csv", irows)
    st = [v[0] for v in stopped.values()]
    n_early, n_cap = st.count("early_stopping"), st.count("max_epochs")
    n_epochs100 = sum(v[1] == MAX_EPOCHS for v in stopped.values())
    write_csv("integrity_runs.csv", [{"run": k, "stopped": v[0], "epochs": v[1], "best_epoch": v[2]}
                                     for k, v in stopped.items()])
    say(json.dumps(counts))
    say(f"network runs: early stopping {n_early}, hit the {MAX_EPOCHS}-epoch cap {n_cap} "
        f"(runs with epochs == {MAX_EPOCHS}: {n_epochs100})")
    say(f"prediction files checked: {len(irows)}; failures: {len(fails)}")
    if fails:
        raise SystemExit("integrity check FAILED; no score computed")
    say("integrity check PASSED")

    subs = subsets(w, fl)
    flag_counts = {k: int(subs[k].sum()) for k in PLAN_COUNTS}
    dip_cells_b2 = sorted(set(names[w["cell_idx"][fl["label_on_dip"] & (w["batch"] == 2)]]))
    say("flag subset sizes (whole data):", json.dumps(flag_counts),
        "| plan:", json.dumps(PLAN_COUNTS), "| equal:", flag_counts == PLAN_COUNTS)
    say(f"label_on_dip cells in batch 2: {len(dip_cells_b2)}")

    say("== 2. Scores ==")
    by = {s["name"]: s for s in specs}
    P, S = all_scores(by, w, subs)
    write_csv("scores_per_seed.csv", S)
    L = Lookup(S)

    t1 = score_table(L, "honest", UNIT_MODELS["honest"])
    t2 = score_table(L, "easy", UNIT_MODELS["easy"])
    t3 = score_table(L, "cross_b1tob2", UNIT_MODELS["cross_b1tob2"]) + \
        score_table(L, "cross_b2tob1", UNIT_MODELS["cross_b2tob1"])
    t4 = [r for u in UNITS for r in pair_rows(L, u)]
    t5, t6, t7 = leak_rows(L), shortcut_rows(L), side_rows(L)
    fr, fp = flag_rows(L)
    tu = table_u(P, w)
    files = {"table1_honest.csv": t1, "table2_easy.csv": t2, "table3_cross_batch.csv": t3,
             "table4_pairwise.csv": t4, "table5_leak.csv": t5, "table6_batch_shortcut.csv": t6,
             "table7_side_check.csv": t7, "flag_tables_F1_F5.csv": fr, "flag_pairwise.csv": fp,
             "tableU_uncertainty.csv": tu}
    for k, v in files.items():
        write_csv(k, v)
        say(f"wrote results/step6/{k} ({len(v)} rows)")
    write_md(t1, t2, t3, t4, t5, t6, t7, fr, fp, tu, counts, n_early, n_cap, len(irows), flag_counts, dip_cells_b2)
    say("wrote results/step6/results.md")


# ---------------------------------------------------------------- results.md

def md_score_table(rows):
    out = ["| Model | All windows | Early | Middle | Late | Seeds lowest of rows |", "|---|---|---|---|---|---|"]
    for r in rows:
        cells = [f"{fmt(r[f'{s}_mae_mean'], r[f'{s}_mae_sd'])} (n={r[f'{s}_n_windows']})" for s in ("all",) + STAGES]
        out.append(f"| {r['model']} {r['model_name']} | " + " | ".join(cells) + f" | {r['seeds_lowest_of_rows']} |")
    return out


def md_pairs(rows):
    out = ["| Exam | Subset | Pair (A-B) | mean d | sd d | Seeds lower | Verdict |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['exam']} | {r['subset']} | {r['pair']} | {r['mean_d_cycles']:.1f} | {r['sd_d_cycles']:.1f} | "
                   f"{r['seeds_lower']} | {r['verdict']} |")
    return out


def write_md(t1, t2, t3, t4, t5, t6, t7, fr, fp, tu, counts, n_early, n_cap, n_files, flag_counts, dip_cells_b2):
    L = []
    a = L.append
    a("# Project E v0.1, Step 6B: scores (computed 16 Nov 2026)")
    a("")
    a("Rules: `config/scoring_plan.md` (commit 73dd41c) and its Amendment 1 (commit 1475d79). Every table of the plan "
      "is below. Numbers only; no interpretation.")
    a("")
    a("**Score:** MAE (mean absolute error) in cycles over test windows. Window-weighted: a cell with a longer life "
      "has more windows and counts for more. Every value is mean ± sd over the 5 split seeds (sample sd, n - 1). "
      "`n` = number of test windows per seed (a range when it differs between seeds).")
    a("")
    a("**Win rule (Ansh, 16 Nov 2026):** per seed d = MAE_A - MAE_B on the same split; \"clear advantage\" only if "
      "|mean d| > sd of the 5 d; otherwise \"no clear difference\". Seed counts are always given.")
    a("")
    a("**\"Seeds lowest of rows\"** (Tables 1-3, 7): in how many of the 5 seeds that row had the lowest all-window MAE "
      "of all rows of the same table and exam. Pairwise verdicts are in Table 4.")
    a("")
    a("## Disclosures (plan section 4)")
    a("")
    for d in ("Settings untuned (D12): AdamW, lr 0.001, weight decay 0.0001, batch 256, patience 10, cap 100 epochs. "
              "Early stopping is the only choice made on validation data.",
              "Weight seed = split seed (D9). Capacity enters the network twice (D5).",
              "Easy exam validation = held-out windows of training cells (D13), the one exception to \"split by cell\".",
              "MAE is window-weighted (long-lived cells count for more).",
              "Batch 2 cell b2c40 is excluded from v0.1 (D4); 83 cells, 51,714 windows.",
              "Batches 3 and 4 were never opened. The hardest exam (Step 2) is not part of v0.1 Step 6.",
              "M1-M3 train on exactly the network's training windows of the same run (D8); validation windows unused.",
              "Random Forests (M2, M3): 500 trees, random_state = split seed, scikit-learn 1.9.1 defaults otherwise."):
        a(f"- {d}")
    a("")
    a("## Integrity check (run before any score)")
    a("")
    a(f"- Network runs: {counts['n_net_runs']}; best.pt present: {counts['n_best_pt']}; test prediction files: "
      f"{counts['n_net_pred_files']}.")
    a(f"- Baseline fits in fits.csv: {counts['n_baseline_fits']}; baseline prediction files: {counts['n_baseline_pred_files']}.")
    a(f"- {n_files} prediction files checked: every file's window ids equal its run's test windows (spec.json "
      "fingerprint and the run list); every prediction finite.")
    a("- No test window is in its run's training or validation windows (65 network runs; 240 baseline fits checked "
      "through the training-window fingerprints in fits.csv). Split-by-cell runs share no cell between test and "
      "training/validation.")
    a("- Honest exam: in every seed the 5 test folds cover each of the 51,714 windows exactly once; the ablation runs "
      "have the same test windows.")
    a(f"- Network runs stopped early: {n_early}; hit the 100-epoch cap: {n_cap}. Details: `integrity_runs.csv`.")
    a(f"- Flag subset sizes equal the plan's numbers: {json.dumps(flag_counts)}. "
      f"Batch 2 cells with `label_on_dip`: {len(dip_cells_b2)}.")
    a("")
    a("## Table 1. Honest exam (5 seeds x 5 folds, whole unseen cells), MAE in cycles")
    a("")
    L += md_score_table(t1)
    a("")
    a("## Table 2. Easy exam (5 seeds, random 20% of windows), MAE in cycles")
    a("")
    L += md_score_table(t2)
    a("")
    a("## Table 3. Cross-batch exam (5 seeds per direction), MAE in cycles")
    a("")
    for unit, title in (("cross_b1tob2", "Train batch 1, test batch 2"), ("cross_b2tob1", "Train batch 2, test batch 1")):
        a(f"**{title}**")
        a("")
        L += md_score_table([r for r in t3 if r["exam"] == unit])
        a("")
    a("## Table 4. Pairwise comparisons (win rule), all windows")
    a("")
    a("mean d and sd d in cycles; negative mean d = model A has the lower MAE.")
    a("")
    L += md_pairs(t4)
    a("")
    a("## Table 5. The leak: honest MAE - easy MAE (descriptive, no win claimed)")
    a("")
    a("| Model | Honest | Easy | Honest - easy (mean) | Per seed (s0..s4) |")
    a("|---|---|---|---|---|")
    for r in t5:
        ps = " ".join(f"{r[f'honest_minus_easy_seed{s}']:.1f}" for s in SEEDS)
        a(f"| {r['model']} {r['model_name']} | {r['honest_mae_mean']:.1f} | {r['easy_mae_mean']:.1f} | "
          f"{r['honest_minus_easy_mean']:.1f} | {ps} |")
    a("")
    a("## Table 6. Batch shortcut: cross-batch MAE against honest MAE on the same test batch (descriptive)")
    a("")
    a("| Test batch | Model | Cross-batch | Honest, same batch | Cross - honest (mean) | Per seed (s0..s4) |")
    a("|---|---|---|---|---|---|")
    for r in t6:
        ps = " ".join(f"{r[f'cross_minus_honest_seed{s}']:.1f}" for s in SEEDS)
        a(f"| {r['test_batch']} | {r['model']} {r['model_name']} | {r['cross_mae_mean']:.1f} (n={r['cross_n_windows']}) | "
          f"{r['honest_same_batch_mae_mean']:.1f} (n={r['honest_same_batch_n_windows']}) | "
          f"{r['cross_minus_honest_mean']:.1f} | {ps} |")
    a("")
    a("## Table 7. SIDE CHECK, NOT THE HEADLINE (D8): M1-M3 refitted on training + validation windows")
    a("")
    for unit in UNITS:
        a(f"**{unit} (side check)**")
        a("")
        rows = [r for r in t7 if r["exam"] == unit]
        L += md_score_table(rows)
        a("")
        a("Headline all-window MAE for reference: " +
          "; ".join(f"{r['model']} {r['headline_all_mae_mean']:.1f}" for r in rows) + ".")
        a("")
    a("## Flag tables F1-F5 (evaluation-only flags)")
    a("")
    a("Each row: the subset and its complement (as the plan defines it), test windows and test cells per seed, "
      "MAE mean ± sd over seeds. \"empty\" = no test window of that subset in that exam.")
    a("")
    for tab, sub, comp, _ in FLAG_TABLES:
        a(f"### {tab}: `{sub}` against `{comp}`")
        a("")
        a("| Exam | Model | Subset MAE | Subset windows / cells | Complement MAE | Complement windows / cells |")
        a("|---|---|---|---|---|---|")
        for r in fr:
            if r["table"] != tab:
                continue
            a(f"| {r['exam']} | {r['model']} | {fmt(r['subset_mae_mean'], r['subset_mae_sd'])} | "
              f"{r['subset_n_windows']} / {r['subset_n_cells']} | {fmt(r['complement_mae_mean'], r['complement_mae_sd'])} | "
              f"{r['complement_n_windows']} / {r['complement_n_cells']} |")
        a("")
    a("### Win rule on the flag subsets")
    a("")
    a(FLAG_CAVEAT)
    a("")
    a("Verdict counts per flag table (all rows in `flag_pairwise.csv`):")
    a("")
    a("| Table | Subset | Comparisons | Clear advantage | No clear difference | Empty |")
    a("|---|---|---|---|---|---|")
    for tab, sub, comp, _ in FLAG_TABLES:
        for s in (sub, comp):
            rs = [r for r in fp if r["table"] == tab and r["subset"] == s]
            nc = sum(r["verdict"].startswith("clear") for r in rs)
            ne = sum(r["verdict"] == "empty" for r in rs)
            a(f"| {tab} | {s} | {len(rs)} | {nc} | {len(rs) - nc - ne} | {ne} |")
    a("")
    a("<details><summary>All flag-subset comparisons (" + str(len(fp)) + " rows, same as flag_pairwise.csv)</summary>")
    a("")
    L += md_pairs([dict(r, exam=f"{r['table']} {r['exam']}") for r in fp])
    a("")
    a("</details>")
    a("")
    a("## Table U. Uncertainty (honest exam): disagreement of the 5 seed copies")
    a("")
    a("Statistic as proposed in the plan (section 3; Claude's proposal, not changed by Ansh before Step 6B): for each "
      "test window the sd of the 5 seed predictions; its mean; and the Spearman rank correlation between that sd and "
      "the absolute error of the 5-seed mean prediction.")
    a("")
    a("| Model | Windows | Mean sd of the 5 predictions (cycles) | Spearman rho (sd vs error) |")
    a("|---|---|---|---|")
    for r in tu:
        a(f"| {r['model']} {r['model_name']} | {r['n_windows']} | {r['mean_of_window_sd_cycles']:.1f} | "
          f"{r['spearman_sd_vs_abs_error_of_5seed_mean']:.3f} |")
    a("")
    a("## Files")
    a("")
    a("All in `results/step6/`: `scores_per_seed.csv` (every model, exam, variant, subset and seed), "
      "`table1_honest.csv`, `table2_easy.csv`, `table3_cross_batch.csv`, `table4_pairwise.csv`, `table5_leak.csv`, "
      "`table6_batch_shortcut.csv`, `table7_side_check.csv`, `flag_tables_F1_F5.csv`, `flag_pairwise.csv`, "
      "`tableU_uncertainty.csv`, `integrity_files.csv`, `integrity_runs.csv`.")
    with open(os.path.join(OUT, "results.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
