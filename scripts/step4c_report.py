"""Step 4C, report only (Q1-Q4). Changes no data, window, split or flag file.

  python -I scripts/step4c_report.py                 # Q1-Q4 (raw cells in child processes)
  python -I scripts/step4c_report.py --counter CELL  # per-cycle counter table of one cell (CSV to stdout)
  python -I scripts/step4c_report.py --hold CELL CYCLE   # the end of one discharge, reading by reading

Raw files are opened only through the allow-list loader, one cell per fresh process.
"""
import csv
import io as _io
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.curves import cell_rows, load_compact  # noqa: E402
from projecte.io import NOMINAL_AH, RAW_DIR, WINDOWS, load_cell  # noqa: E402
from projecte.splits import SEEDS  # noqa: E402
from projecte.validity import excluded_cells  # noqa: E402

RES = os.path.join(ROOT, "results")
Q1_CELL, Q1_CYCLES = "MATR_b1c0", (767, 768)
Q1_COMPARE = "MATR_b1c3"          # a cell whose counter behaves, for comparison
Q3_CELL, Q3_CYCLE = "MATR_b1c3", 100


def counter_row(c):
    """Three records of one cycle's discharged charge, plus where its discharge sits in time."""
    t = np.asarray(c["time_in_s"], float); I = np.asarray(c["current_in_A"], float)
    V = np.asarray(c["voltage_in_V"], float); Q = np.asarray(c["discharge_capacity_in_Ah"], float)
    ql = np.asarray(c["Qdlin"], float)
    k = np.where(I < -0.001)[0]
    if len(k) < 2:
        return None
    sp = slice(k[0], k[-1] + 1)
    ts, Is, Vs, Qs = t[sp], I[sp], V[sp], Q[sp]
    # current is stored in multiples of the 1.1 A rating (Step 4B item 27): charge = |I| x 1.1 x dt / 3600
    dq = 0.5 * (-Is[1:] - Is[:-1]) * np.diff(ts) * NOMINAL_AH / 3600
    integ = np.concatenate([[0.0], np.cumsum(dq)])
    j = int(np.argmax(Vs <= 2.0005)) if (Vs <= 2.0005).any() else len(Vs) - 1   # first reading at the 2.0 V line
    def ratio_at(f):
        i = int(np.searchsorted(integ, f * integ[-1]))
        return float((Qs[i] - Qs[0]) / integ[i]) if integ[i] > 0 else float("nan")
    return {
        "cycle": c["cycle_number"],
        "counter_max_Ah": round(float(Q.max()), 5),                 # = our capacity value
        "counter_first_reading_Ah": round(float(Q[0]), 6),
        "counter_at_2V_line_Ah": round(float(Qs[j]), 5),
        "curve_last_value_Ah": round(float(ql[-1]), 5),
        "current_x_time_Ah": round(float(integ[-1]), 5),            # |I| x 1.1 x time, whole discharge
        "current_x_time_to_2V_Ah": round(float(integ[j]), 5),
        "counter_over_current_x_time_at_25pct": round(ratio_at(0.25), 4),
        "counter_over_current_x_time_at_50pct": round(ratio_at(0.50), 4),
        "counter_over_current_x_time_at_end": round(float((Qs[-1] - Qs[0]) / integ[-1]), 4),
        "largest_counter_step_Ah": round(float(np.diff(Qs).max()), 5),
        "seconds_constant_current": round(float(ts[j] - ts[0]), 1),
        "seconds_at_2V_hold": round(float(ts[-1] - ts[j]), 1),
        "last_discharge_current": round(float(Is[-1]), 4),
        "record_start_s": float(t[0]), "record_end_s": float(t[-1]),
    }


def counter_mode(cell):
    d = load_cell(os.path.join(RAW_DIR, f"{cell}.pkl"))
    w = None
    for c in d["cycle_data"]:
        r = counter_row(c)
        if r is None:
            continue
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(r)); w.writeheader()
        w.writerow(r)


def hold_mode(cell, cycle):
    d = load_cell(os.path.join(RAW_DIR, f"{cell}.pkl"))
    c = next(x for x in d["cycle_data"] if x["cycle_number"] == cycle)
    t = np.asarray(c["time_in_s"], float); I = np.asarray(c["current_in_A"], float)
    V = np.asarray(c["voltage_in_V"], float); Q = np.asarray(c["discharge_capacity_in_Ah"], float)
    ql = np.asarray(c["Qdlin"], float)
    k = np.where(I < -0.001)[0]
    j = k[0] + int(np.argmax(V[k] <= 2.0005))
    print(f"  {cell} cycle {cycle}: discharge readings {len(k)}; first reading at the 2.0 V line: index {j}")
    print(f"  {'s after 2.0 V':>13s} {'voltage V':>10s} {'current (x1.1 A)':>17s} {'counter Ah':>11s}")
    show = list(range(j - 3, j + 1)) + [i for i in range(j + 1, k[-1] + 1) if i in (j + 2, j + 4, j + 6, j + 9, j + 14, j + 20, j + 30, j + 45, j + 60, j + 80)] + list(range(k[-1] - 1, min(k[-1] + 3, len(t))))
    seen = set()
    for i in show:
        if i in seen or i >= len(t):
            continue
        seen.add(i)
        print(f"  {t[i] - t[j]:13.1f} {V[i]:10.4f} {I[i]:17.4f} {Q[i]:11.5f}")
    hold = V[j:k[-1] + 1]
    print(f"  during the hold: {k[-1] - j + 1} readings over {t[k[-1]] - t[j]:.1f} s; voltage {hold.min():.4f} to {hold.max():.4f} V; "
          f"current from {I[j]:.3f} to {I[k[-1]]:.3f}; counter from {Q[j - 1]:.5f} (last reading above 2.0 V) to {Q.max():.5f}")
    print(f"  curve's last value (at the 2.0 V mark) {ql[-1]:.5f}; counter's largest value {Q.max():.5f}; gap {Q.max() - ql[-1]:.5f} Ah; "
          f"charged during the hold {Q.max() - Q[j - 1]:.5f} Ah")


def child(*args):
    out = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), *args], check=True, capture_output=True, text=True)
    return out.stdout


def main():
    compact = load_compact()
    names = [str(x) for x in compact["cell_id"]]
    excl = excluded_cells()

    # ------------------------------------------------------------------ Q1
    print("Q1. b1c0: THREE RECORDS OF THE SAME DISCHARGE")
    print("  The BatteryLife files hold no per-cycle summary capacity: a cell has the keys cell_id, cycle_data and")
    print("  14 metadata fields; a cycle has cycle_number, current_in_A, voltage_in_V, charge_capacity_in_Ah,")
    print("  discharge_capacity_in_Ah, time_in_s, temperature_in_C, internal_resistance_in_ohm and Qdlin.")
    print("  So the 'dataset's own summary' is not in our copy. Compared instead: the counter (discharge_capacity_in_Ah;")
    print("  its largest value is our capacity value), the curve's last value, and current x time from the raw readings.")
    tabs = {}
    for cell in (Q1_CELL, Q1_COMPARE):
        rows = list(csv.DictReader(_io.StringIO(child("--counter", cell))))
        tabs[cell] = rows
        with open(os.path.join(RES, f"step4c_q1_counter_{cell}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"  -> results/step4c_q1_counter_{cell}.csv")
    T = {k: np.array([float(r[k]) for r in tabs[Q1_CELL]]) for k in tabs[Q1_CELL][0]}
    U = {k: np.array([float(r[k]) for r in tabs[Q1_COMPARE]]) for k in tabs[Q1_COMPARE][0]}
    cyc = T["cycle"].astype(int)
    c0 = names.index(Q1_CELL); a, b = cell_rows(compact, c0)
    kept = cyc <= (b - a)
    cap = compact["capacity"][a:b].astype(float)
    assert np.allclose(T["counter_max_Ah"][kept], cap, atol=1e-5)    # our capacity value is the counter's largest value
    x = cap
    dev = np.array([x[i] - np.median([x[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(x)]) for i in range(len(x))])
    from projecte.validity import fails_B, fails_R
    q0 = compact["qdlin"][a:b]
    passRB = ~(fails_R(q0) | fails_B(q0))
    off_all = np.abs(dev) > 0.005
    off = off_all & passRB
    print(f"  kept cycles {b - a}; capacity off its neighbours (A5 definition): {int(off_all.sum())}, of which pass R and B: {int(off.sum())}"
          f" (the other: " + ", ".join(f"cycle {int(c)}" for c in np.arange(1, b - a + 1)[off_all & ~passRB]) + ")")
    print(f"  the {int(off.sum())} cycles span cycles {int(np.arange(1, b - a + 1)[off].min())} to {int(np.arange(1, b - a + 1)[off].max())}")
    keys = ("counter_max_Ah", "curve_last_value_Ah", "current_x_time_Ah", "counter_at_2V_line_Ah", "current_x_time_to_2V_Ah",
            "seconds_constant_current", "seconds_at_2V_hold")
    for cy in Q1_CYCLES + (769,):
        i = int(np.where(cyc == cy)[0][0])
        print(f"  cycle {cy}: " + "; ".join(f"{k} {T[k][i]:.5g}" for k in keys)
              + f"; counter / (current x time) at 25% {T['counter_over_current_x_time_at_25pct'][i]}, 50% {T['counter_over_current_x_time_at_50pct'][i]}, end {T['counter_over_current_x_time_at_end'][i]}")
    Tk = {k: v[kept] for k, v in T.items()}
    def summ(lbl, m):
        d1 = Tk["counter_max_Ah"][m] - Tk["current_x_time_Ah"][m]
        d2 = Tk["curve_last_value_Ah"][m] - Tk["current_x_time_to_2V_Ah"][m]
        d3 = Tk["counter_max_Ah"][m] - Tk["curve_last_value_Ah"][m]
        r50 = Tk["counter_over_current_x_time_at_50pct"][m]
        print(f"  {lbl:34s} n {int(m.sum()):5d} | counter - current x time: median {np.median(d1):+.4f} (p5 {np.percentile(d1, 5):+.4f}, p95 {np.percentile(d1, 95):+.4f})"
              f" | curve end - current x time to 2.0 V: median {np.median(d2):+.4f} (p5 {np.percentile(d2, 5):+.4f}, p95 {np.percentile(d2, 95):+.4f})"
              f" | counter - curve end: median {np.median(d3):+.4f} | counter/(I x t) at 50%: median {np.median(r50):.4f}")
    summ(f"b1c0, the {int(off.sum())} off cycles", off)
    summ("b1c0, other cycles 173-1805", ~off_all & (Tk["cycle"] >= 173) & (Tk["cycle"] <= 1805))
    summ("b1c0, cycles 1-172", Tk["cycle"] < 173)
    Uk = {k: v[U["cycle"] <= int(np.diff(compact["start"])[names.index(Q1_COMPARE)])] for k, v in U.items()}
    d1 = Uk["counter_max_Ah"] - Uk["current_x_time_Ah"]; d2 = Uk["curve_last_value_Ah"] - Uk["current_x_time_to_2V_Ah"]
    print(f"  {'b1c3 (comparison), all kept':34s} n {len(d1):5d} | counter - current x time: median {np.median(d1):+.4f} (p5 {np.percentile(d1, 5):+.4f}, p95 {np.percentile(d1, 95):+.4f})"
          f" | curve end - current x time to 2.0 V: median {np.median(d2):+.4f} (p5 {np.percentile(d2, 5):+.4f}, p95 {np.percentile(d2, 95):+.4f})")
    for lbl, TT in (("b1c0", Tk), ("b1c3", Uk)):
        d = TT["counter_max_Ah"] - TT["current_x_time_Ah"]
        for lo, hi in ((1, 172), (173, 1805), (1806, 10 ** 6)):
            m = (TT["cycle"] >= lo) & (TT["cycle"] <= hi)
            if m.any():
                print(f"  {lbl} cycles {lo}-{min(hi, int(TT['cycle'].max()))}: n {int(m.sum())}; counter short of current x time by more than "
                      f"0.002 Ah: {int((d[m] < -0.002).sum())}, 0.005: {int((d[m] < -0.005).sum())}, 0.01: {int((d[m] < -0.01).sum())}; worst {d[m].min():+.4f}")
    # cycle boundaries
    first0 = np.abs(Tk["counter_first_reading_Ah"]) < 1e-3
    cont = np.abs(Tk["record_start_s"][1:] - Tk["record_end_s"][:-1]) < 1e-6
    cutoff = np.abs(Tk["last_discharge_current"] + 0.02) < 0.006
    print("  record whose counter does not start at 0: " + ", ".join(f"cycle {int(c)} ({v:.4f} Ah)" for c, v in zip(Tk["cycle"][~first0], Tk["counter_first_reading_Ah"][~first0])))
    print(f"  cycle boundaries (b1c0, kept cycles): counter starts at 0 in {int(first0.sum())} of {len(first0)} records; "
          f"record starts where the previous one ended in {int(cont.sum())} of {len(cont)}; "
          f"discharge ends at the 0.02 cut-off current in {int(cutoff.sum())} of {len(cutoff)} (off cycles: {int(cutoff[off].sum())} of {int(off.sum())})")
    print(f"  constant-current seconds, off cycles vs their 2 neighbours on each side: median difference "
          f"{np.median([Tk['seconds_constant_current'][i] - np.median([Tk['seconds_constant_current'][j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(off)]) for i in np.where(off)[0]]):+.1f} s")

    # ------------------------------------------------------------------ Q2
    print("\nQ2. LABELS: IS THE CAPACITY AT THE LABEL CYCLE A ONE-CYCLE DIP?")
    print("  dip = capacity at the label cycle more than 0.005 Ah below the median of the 4 cycles before it")
    rows = []
    for c, n in enumerate(names):
        if n in excl:
            continue
        a, b = cell_rows(compact, c)
        lab = int(compact["label"][c]); nrec = int(compact["n_record"][c])
        capc = compact["capacity"][a:b].astype(float)
        if lab > nrec:
            rows.append([n, lab, nrec, "label beyond the record", "", "", "", ""])
            continue
        v = capc[lab - 1]; med4 = float(np.median(capc[lab - 5: lab - 1]))
        rows.append([n, lab, nrec, "in record", round(v, 5), round(med4, 5), round(v - med4, 5), bool(v - med4 < -0.005)])
    with open(os.path.join(RES, "step4c_q2_label_dips.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["cell", "label", "cycles_in_record", "label_cycle", "capacity_at_label_Ah",
                                         "median_of_4_before_Ah", "difference_Ah", "dip_more_than_0.005"]); w.writerows(rows)
    inrec = [r for r in rows if r[3] == "in record"]
    dips = [r for r in inrec if r[7]]
    d = np.array([r[6] for r in inrec])
    print(f"  cells {len(rows)}; label cycle in the record {len(inrec)}; label beyond the record {len(rows) - len(inrec)}: "
          + ", ".join(r[0][5:] for r in rows if r[3] != "in record"))
    print(f"  difference (label cycle - median of 4 before), Ah: min {d.min():+.5f}, median {np.median(d):+.5f}, max {d.max():+.5f}")
    print(f"  one-cycle dips: {len(dips)}" + (": " + "; ".join(f"{r[0][5:]} label {r[1]}: {r[4]} vs {r[5]} ({r[6]:+.4f})" for r in dips) if dips else ""))
    near = sorted(inrec, key=lambda r: r[6])[:5]
    print("  the 5 largest drops at the label cycle: " + "; ".join(f"{r[0][5:]} {r[6]:+.4f}" for r in near))
    print("  -> results/step4c_q2_label_dips.csv")

    # ------------------------------------------------------------------ Q3
    print("\nQ3. THE GAP, FROM ONE HEALTHY RAW CYCLE")
    print(child("--hold", Q3_CELL, str(Q3_CYCLE)), end="")

    # ------------------------------------------------------------------ Q4
    print("\nQ4. FINAL COUNTS")
    with np.load(WINDOWS, allow_pickle=False) as z:
        W = {k: z[k] for k in ("cell_idx", "batch", "t")}
    cells = np.unique(W["cell_idx"])
    nb = {bt: int(sum(compact["batch"][c] == bt for c in cells)) for bt in (1, 2)}
    n = len(W["t"])
    print(f"  cells {len(cells)} (batch 1: {nb[1]}, batch 2: {nb[2]}); excluded by decision: {sorted(excl)}")
    print(f"  windows {n} (batch 1: {int((W['batch'] == 1).sum())}, batch 2: {int((W['batch'] == 2).sum())})")
    cid = {names[c]: c for c in cells}
    for s in SEEDS:
        with np.load(os.path.join(ROOT, "splits", f"easy_seed{s}.npz")) as z:
            te = len(z["test_idx"])
        with open(os.path.join(ROOT, "splits", f"honest_seed{s}.json")) as fh:
            folds = json.load(fh)["folds"]
        fw = [int(np.isin(W["cell_idx"], [cid[x] for x in f]).sum()) for f in folds]
        print(f"  seed {s}: easy train {n - te} / test {te}; honest test windows per fold {fw} (cells {[len(f) for f in folds]})")
    with open(os.path.join(ROOT, "splits", "cross_batch.json")) as fh:
        cb = json.load(fh)
    for k, v in cb.items():
        tr = int(np.isin(W["cell_idx"], [cid[x] for x in v["train"]]).sum()); te = int(np.isin(W["cell_idx"], [cid[x] for x in v["test"]]).sum())
        print(f"  cross-batch {k}: train {len(v['train'])} cells / {tr} windows; test {len(v['test'])} cells / {te} windows")
    with np.load(os.path.join(ROOT, "data", "compact", "dev_window_flags.npz")) as z:
        v5 = z["valid_at_B0005"]
    print(f"  D3 sensitivity subset (windows also valid at B = 0.005): {int(v5.sum())} of {n}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--counter":
        counter_mode(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "--hold":
        hold_mode(sys.argv[2], int(sys.argv[3]))
    else:
        main()
