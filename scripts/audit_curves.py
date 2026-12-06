"""Step 4B: audit of corrupted curves. REPORT ONLY.

Historical: run on the Step 4 window file (commit 571a95e, 53,014 windows). Since
Step 4C the window file follows the validity rule, so a rerun gives other counts.

Reads data/compact/dev_compact.npz and data/compact/dev_windows.npz; writes
nothing but CSV tables in results/. No data file, window file or split is
changed. Batches 3 and 4 are never touched (the loader refuses them).

Two checks, each run on ONE curve alone (no neighbours, no future cycles).
A curve is the 1,000 values q[0..999] of discharge capacity at the voltage
marks 3.6 V ... 2.0 V.
  Check R (range):    every value satisfies  -0.05 <= q[i] <= 1.2  (Ah)
  Check B (backward): backward(q) <= tolerance, where
        backward(q) = sum over i = 0..998 of max(0, q[i] - q[i+1])   (Ah)
      Discharge capacity is a running total, so along the ruler it should only
      rise. backward(q) adds up every step where it falls instead.

Usage:
  python -I scripts/audit_curves.py            # A1-A3, A5-A8, then A4 (one fresh process per cell)
  python -I scripts/audit_curves.py --raw MATR_b2c40 73,310,100   # A4 detail for one cell
  python -I scripts/audit_curves.py --scan MATR_b2c40 498         # A4 signs for every kept cycle of one cell (CSV to stdout)
"""
import csv
import os
import subprocess
import sys

import numpy as np

sys.stdout.reconfigure(line_buffering=True)   # keep parent and child output in order when redirected
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.curves import REF_CYCLES, cell_rows, load_compact  # noqa: E402
from projecte.io import RAW_DIR, V_GRID, WINDOWS, load_cell  # noqa: E402

RES = os.path.join(ROOT, "results")
# Step 4B inspected this cycle because Step 4 excluded it by name. Since Step 4C it is
# removed by Check E (projecte/validity.py); this constant is for the audit printout only.
INSPECTED_CYCLES = (("MATR_b2c27", 118),)
R_LO, R_HI = -0.05, 1.2
TOL = 0.02
THRESHOLDS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
# A4: cycles opened in the raw files (chosen from the A1/A3 tables; see NOTES.md)
RAW_PICKS = (("MATR_b2c40", (73, 310, 100)),     # fails R and B; fails B only; valid
             ("MATR_b1c3", (11, 155, 100)),      # two cycles failing R (11 = the batch 1 disturbance); valid
             ("MATR_b2c37", (246, 100)),         # the -1,186 / +1,431 Ah cycle; valid
             ("MATR_b2c3", (249,)),              # passes R and B, capacity 0.035 Ah below its neighbours
             ("MATR_b1c0", (768, 767)),          # passes R and B, capacity 0.035 Ah below its neighbours; its neighbour
             ("MATR_b2c27", (118,)),             # the cycle excluded by name
             ("MATR_b1c41", (10,)))              # a reference cycle failing B


def backward(q):
    d = np.diff(np.asarray(q, dtype=np.float64), axis=-1)
    return np.where(d < 0, -d, 0.0).sum(axis=-1)


def fails_range(q):
    q = np.asarray(q)
    return ((q < R_LO) | (q > R_HI)).any(axis=-1)


def write_csv(name, header, rows):
    path = os.path.join(RES, name)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
    print(f"  -> results/{name}")


def ranges(nums):
    """[3, 4, 5, 9] -> '3-5, 9'"""
    nums = sorted(int(x) for x in nums)
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ", ".join(out)


# ----------------------------------------------------------------------------- A4 (raw)
# Signs of trouble that can be read off the raw readings of ONE cycle. "Inside the
# discharge" = from the first to the last reading with current below -0.05.
#   restart     : the voltage jumps UP by more than 0.1 V between two readings inside
#                 the discharge (a normal discharge only falls; every cycle has one
#                 harmless blip of about 0.03 V at the 2.0 V end, far below 0.1 V)
#   counter_drop: the tester's running total of discharge capacity steps DOWN by
#                 more than 0.001 Ah inside the discharge
#   late_start  : the first discharge reading is already below 3.5 V (normal: 3.59 V),
#                 so the start of the discharge is missing from the record
#   stalled     : more than 10 s in which consecutive readings repeat the same voltage and
#                 the same running total although the full discharge current is flowing
#   flicker     : 3 or more upward voltage jumps of 5 mV to 0.1 V while above 2.1 V
SIGNS = ("restart", "counter_drop", "late_start", "stalled", "flicker")


def cycle_signs(c):
    t = np.asarray(c["time_in_s"], float); I = np.asarray(c["current_in_A"], float)
    V = np.asarray(c["voltage_in_V"], float); Qd = np.asarray(c["discharge_capacity_in_Ah"], float)
    k = np.where(I < -0.05)[0]
    if len(k) < 2:
        return None
    sp = slice(k[0], k[-1] + 1)
    Vs, Qs, ts, Is = V[sp], Qd[sp], t[sp], I[sp]
    dV, dQ, dt = np.diff(Vs), np.diff(Qs), np.diff(ts)
    small_up = (dV > 0.005) & (dV <= 0.1) & (Vs[:-1] > 2.1)
    same = (dV == 0) & (dQ == 0) & (Is[:-1] < -3.5) & (dt > 1)      # readings repeated while time moves on
    frozen = float(dt[same].sum())
    return {
        "readings": len(t), "discharge_readings": len(k),
        "time_steps_backward": int((np.diff(t) < 0).sum()),
        "largest_time_step_backward_s": float(max(0.0, -np.diff(t).min())),
        "all_finite": bool(np.isfinite(np.concatenate([t, I, V, Qd])).all()),
        "voltage_first_discharge_reading": round(float(Vs[0]), 4),
        "largest_voltage_jump_up_V": round(float(dV.max()), 4),
        "voltage_before_that_jump_V": round(float(Vs[int(np.argmax(dV))]), 4),
        "capacity_at_that_jump_Ah": round(float(Qs[int(np.argmax(dV))]), 4),
        "small_jumps_up_5mV_to_100mV_above_2.1V": int(small_up.sum()),
        "largest_counter_step_down_Ah": round(float(max(0.0, -dQ.min())), 5),
        "seconds_of_repeated_readings": round(frozen, 1),
        "readings_not_discharging_inside": int((Is >= -0.05).sum()),
        "raw_capacity_max_Ah": round(float(Qd.max()), 5),
        "restart": bool(dV.max() > 0.1), "counter_drop": bool(-dQ.min() > 0.001),
        "late_start": bool(Vs[0] < 3.5), "stalled": bool(frozen > 10), "flicker": bool(small_up.sum() >= 3),
    }


def scan_mode(cell, n_keep):
    """One line of CSV per kept cycle of ONE cell, to stdout (fresh process per cell)."""
    d = load_cell(os.path.join(RAW_DIR, f"{cell}.pkl"))
    w = None
    for c in d["cycle_data"]:
        if c["cycle_number"] > n_keep:
            break
        s = cycle_signs(c)
        if s is None:
            continue
        row = {"cell": cell, "cycle": c["cycle_number"], **s}
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(row)); w.writeheader()
        w.writerow(row)


def raw_mode(cell, cycles):
    """Describe the raw readings of the given cycles of ONE cell (fresh process)."""
    d = load_cell(os.path.join(RAW_DIR, f"{cell}.pkl"))
    by_num = {c["cycle_number"]: c for c in d["cycle_data"]}
    rows = []
    for cy in cycles:
        c = by_num[cy]
        ql = np.asarray(c["Qdlin"], float)
        bad = (np.diff(ql) < -1e-4) | (ql[1:] > R_HI) | (ql[1:] < R_LO) | (ql[:-1] < R_LO)
        rows.append({"cell": cell, "cycle": cy, **cycle_signs(c),
                     "qdlin_min_Ah": round(float(ql.min()), 4), "qdlin_max_Ah": round(float(ql.max()), 4),
                     "qdlin_last_value_Ah": round(float(ql[-1]), 4),
                     "qdlin_backward_Ah": round(float(backward(ql)), 5),
                     "qdlin_marks_out_of_range": int(((ql < R_LO) | (ql > R_HI)).sum()),
                     "qdlin_first_bad_mark_V": round(float(V_GRID[np.where(bad)[0][0]]), 3) if bad.any() else "",
                     "qdlin_fails_R": bool(fails_range(ql)), "qdlin_fails_B": bool(backward(ql) > TOL)})
    with open(os.path.join(RES, f"audit_a4_raw_{cell}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"  {cell}: cycles {[r['cycle'] for r in rows]}  -> results/audit_a4_raw_{cell}.csv")
    for kname in list(rows[0])[2:]:
        print(f"    {kname:40s} " + " | ".join(f"{str(r[kname]):>10s}" for r in rows))


if len(sys.argv) > 1 and sys.argv[1] == "--raw":
    raw_mode(sys.argv[2], [int(x) for x in sys.argv[3].split(",")])
    sys.exit(0)
if len(sys.argv) > 1 and sys.argv[1] == "--scan":
    scan_mode(sys.argv[2], int(sys.argv[3]))
    sys.exit(0)

# ----------------------------------------------------------------------------- compact part
compact = load_compact()
n_cells = len(compact["cell_id"])
N = int(compact["start"][-1])
cell_of = np.repeat(np.arange(n_cells), np.diff(compact["start"]))
batch_of = compact["batch"][cell_of].astype(int)
cyc = compact["cycle"].astype(int)
cap = compact["capacity"].astype(float)
names = np.array([str(x) for x in compact["cell_id"]])
is40 = names[cell_of] == "MATR_b2c40"

bw = np.empty(N); failR = np.empty(N, bool); last_val = np.empty(N); qmin = np.empty(N); qmax = np.empty(N)
for c in range(n_cells):
    a, b = cell_rows(compact, c)
    q = compact["qdlin"][a:b]
    bw[a:b] = backward(q); failR[a:b] = fails_range(q)
    last_val[a:b] = q[:, -1]; qmin[a:b] = q.min(1); qmax[a:b] = q.max(1)
failB = bw > TOL
invalid = failR | failB
n_keep = np.diff(compact["start"]).astype(int)
n_of = n_keep[cell_of]
# the range of cycles the jitter diagnostic looked at: cycle 16 up to 5 before the last kept cycle
in_jitter_range = (cyc >= 16) & (cyc <= n_of - 5)

GROUPS = (("batch 1", batch_of == 1), ("batch 2", batch_of == 2), ("batch 2 without b2c40", (batch_of == 2) & ~is40),
          ("b2c40 alone", is40), ("all 84 cells", np.ones(N, bool)), ("all without b2c40", ~is40))

print(f"kept cycles {N}; cells {n_cells}")
print("\nA1. ONE DEFINITION, ONE COUNT")
print("  backward(q) = sum over the 999 steps of max(0, q[i] - q[i+1]); R: all values in [-0.05, 1.2]; B: backward <= 0.02")
rows = []
for g, m in GROUPS:
    rows.append([g, int(m.sum()), int((failR & ~failB & m).sum()), int((failB & ~failR & m).sum()), int((failR & failB & m).sum()),
                 int((invalid & m).sum()), int((failR & m).sum()), int((failB & m).sum()),
                 int((invalid & in_jitter_range & m).sum()), int((invalid & ~in_jitter_range & m).sum()),
                 len(set(cell_of[invalid & m]))])
hdr = ["group", "kept_cycles", "fail_R_only", "fail_B_only", "fail_both", "fail_R_or_B", "fail_R_total", "fail_B_total",
       "fail_R_or_B_inside_jitter_range_(cycle16..last-5)", "fail_R_or_B_outside_that_range", "cells_with_a_failing_cycle"]
write_csv("audit_a1_counts.csv", hdr, rows)
for r in rows:
    print(f"  {r[0]:24s} kept {r[1]:6d} | R only {r[2]:3d} | B only {r[3]:3d} | both {r[4]:3d} | R or B {r[5]:3d} "
          f"| in jitter range {r[8]:3d} | outside it {r[9]:3d} | cells {r[10]}")
print("  the three Step 4 numbers, recomputed:")
print(f"    '45'  = fail R, all kept cycles: {int(failR.sum())}  (b1 {int((failR & (batch_of == 1)).sum())}, b2 {int((failR & (batch_of == 2)).sum())}) in {len(set(cell_of[failR]))} cells")
print(f"    '252' = fail R or B(0.02), all kept cycles: {int(invalid.sum())} in {len(set(cell_of[invalid]))} cells")
print(f"    '61'  = fail R or B(0.02), only cycles 16..last-5, outside b2c40: {int((invalid & in_jitter_range & ~is40).sum())}"
      f"   (same range, all cells: {int((invalid & in_jitter_range).sum())}; b2c40: {int((invalid & in_jitter_range & is40).sum())})")
out_rng = invalid & ~in_jitter_range
print(f"    cycles failing R or B that the jitter range left out: {int(out_rng.sum())}: "
      + "; ".join(f"{names[cell_of[i]][5:]}/{cyc[i]}" for i in np.where(out_rng)[0]))

# windows under each rule (in memory only)
with np.load(WINDOWS, allow_pickle=False) as z:
    W = {k: z[k] for k in z.files}
wrows = W["rows"]; wbatch = W["batch"].astype(int); wcell = W["cell_idx"].astype(int)
nW = len(wrows)


def windows_hit(bad_cycle_mask):
    return bad_cycle_mask[wrows].any(axis=1)


print("\nA2. TOTAL BACKWARD MOVEMENT PER CYCLE (Ah)")
rows = []
for g, m in GROUPS:
    p = np.percentile(bw[m], [50, 90, 99, 99.9])
    rows.append([g, int(m.sum()), *[round(float(x), 6) for x in p], round(float(bw[m].max()), 4),
                 *[int((bw[m] > th).sum()) for th in THRESHOLDS], int((bw[m] == 0).sum())])
    print(f"  {g:24s} p50 {p[0]:.6f} | p90 {p[1]:.6f} | p99 {p[2]:.6f} | p99.9 {p[3]:.5f} | max {bw[m].max():.3f} || above "
          + " ".join(f"{th}: {int((bw[m] > th).sum())}" for th in THRESHOLDS))
write_csv("audit_a2_backward_distribution.csv",
          ["group", "kept_cycles", "p50", "p90", "p99", "p99_9", "max", *[f"cycles_above_{th}" for th in THRESHOLDS], "cycles_exactly_0"], rows)
# finer view of where the gap is
edges = [0, 1e-4, 2e-4, 5e-4, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 1, np.inf]
rows = []
print("  cycles per band of backward movement (lower edge excluded, upper included; first band includes 0):")
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = (bw > lo) & (bw <= hi) if lo > 0 else (bw <= hi)
    r = [lo, hi, int((sel & (batch_of == 1)).sum()), int((sel & (batch_of == 2) & ~is40).sum()), int((sel & is40).sum()),
         int((sel & failR).sum()), len(set(cell_of[sel & ~is40]))]
    rows.append(r)
    print(f"    ({lo:g}, {hi:g}]  b1 {r[2]:6d} | b2 without c40 {r[3]:6d} | b2c40 {r[4]:4d} | of these fail R {r[5]:3d} | cells (without c40) {r[6]}")
write_csv("audit_a2_backward_bands.csv", ["above", "up_to", "batch1", "batch2_without_b2c40", "b2c40", "of_these_fail_R", "cells_without_b2c40"], rows)
rows = []
print("  windows that would be skipped, of the 53,014 now in the window file (the 10 for b2c27/118 are already out):")
for label, m in [("R only", failR)] + [(f"R + B at {th}", failR | (bw > th)) for th in THRESHOLDS]:
    hit = windows_hit(m)
    r = [label, int(m.sum()), len(set(cell_of[m])), int(hit.sum()), round(100 * hit.mean(), 2), int((hit & (wbatch == 1)).sum()), int((hit & (wbatch == 2)).sum()),
         int((hit & (names[wcell] == "MATR_b2c40")).sum()), nW - int(hit.sum())]
    rows.append(r)
    print(f"    {label:16s} invalid cycles {r[1]:4d} in {r[2]:2d} cells | windows skipped {r[3]:5d} ({r[4]}%) b1 {r[5]} b2 {r[6]} (b2c40 {r[7]}) | windows left {r[8]}")
write_csv("audit_a2_windows_by_tolerance.csv", ["rule", "invalid_cycles", "cells", "windows_skipped", "percent", "skipped_b1", "skipped_b2", "skipped_in_b2c40", "windows_left"], rows)

print("\nA3. b2c40")
c40 = int(np.where(names == "MATR_b2c40")[0][0])
a, b = cell_rows(compact, c40)
inv40 = cyc[a:b][invalid[a:b]]
w40 = wcell == c40
hit = windows_hit(invalid)
print(f"  label {int(compact['label'][c40])}; cycles in the raw record {int(compact['n_record'][c40])}; kept cycles {b - a}")
print(f"  invalid under R + B at 0.02: {len(inv40)} cycles (R only {int((failR & ~failB)[a:b].sum())}, B only {int((failB & ~failR)[a:b].sum())}, both {int((failR & failB)[a:b].sum())})")
print(f"  invalid cycle numbers: {ranges(inv40)}")
print(f"  windows now {int(w40.sum())}; kept under R + B at 0.02: {int((w40 & ~hit).sum())}; skipped {int((w40 & hit).sum())}")
kept_t = W["t"][w40 & ~hit]
print(f"  kept windows end at cycles: {ranges(kept_t)}")
rows = []
for c in np.where(compact["batch"] == 2)[0]:
    a2, b2 = cell_rows(compact, c)
    v = bw[a2:b2][~invalid[a2:b2]]
    rows.append([names[c], b2 - a2, int(invalid[a2:b2].sum()), round(float(np.median(v)), 6), round(float(np.percentile(v, 90)), 6),
                 round(float(np.percentile(v, 99)), 6), round(float(v.max()), 6), round(float((v > 0.001).mean()), 4),
                 int((wcell == c).sum()), int(((wcell == c) & ~hit).sum())])
write_csv("audit_a3_batch2_cells.csv", ["cell", "kept_cycles", "invalid_cycles", "valid_backward_median", "valid_backward_p90", "valid_backward_p99",
                                        "valid_backward_max", "share_valid_above_0.001", "windows_now", "windows_kept_R+B_0.02"], rows)
r40 = [r for r in rows if r[0] == "MATR_b2c40"][0]
oth = np.array([r[3:8] for r in rows if r[0] != "MATR_b2c40"], float)
print(f"  backward movement of VALID cycles (Ah):   b2c40   |  other 42 batch 2 cells: min .. median .. max")
for j, lab in enumerate(("median", "90th percentile", "99th percentile", "maximum", "share above 0.001 Ah")):
    print(f"    {lab:22s} {r40[3 + j]:.6f} | {oth[:, j].min():.6f} .. {np.median(oth[:, j]):.6f} .. {oth[:, j].max():.6f}"
          f"   (b2c40 rank {int((oth[:, j] < r40[3 + j]).sum()) + 1} of 43)")
oinv = np.array([r[2] for r in rows if r[0] != "MATR_b2c40"])
print(f"  invalid cycles per cell, other 42: min {oinv.min()}, median {np.median(oinv):.0f}, max {oinv.max()}; b2c40 {r40[2]}")

print("\nA5. CAPACITY VALUE (largest discharge capacity in the cycle)")
rows = []
for g, m in GROUPS[:2]:
    i0, i1 = np.where(m)[0][np.argmin(cap[m])], np.where(m)[0][np.argmax(cap[m])]
    print(f"  {g}: min {cap[i0]:.4f} Ah ({names[cell_of[i0]][5:]} cycle {cyc[i0]}), max {cap[i1]:.4f} Ah ({names[cell_of[i1]][5:]} cycle {cyc[i1]})")
    rows.append([g, round(cap[i0], 5), names[cell_of[i0]], cyc[i0], round(cap[i1], 5), names[cell_of[i1]], cyc[i1]])
write_csv("audit_a5_capacity_minmax.csv", ["group", "min_Ah", "min_cell", "min_cycle", "max_Ah", "max_cell", "max_cycle"], rows)
# deviation from the median of the 4 neighbours (t-2, t-1, t+1, t+2 of the same cell; fewer at the two ends)
dev = np.full(N, np.nan)
for c in range(n_cells):
    a, b = cell_rows(compact, c)
    x = cap[a:b]
    for i in range(len(x)):
        nb = [x[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(x)]
        dev[a + i] = x[i] - np.median(nb)
off = np.abs(dev) > 0.005
outside = (cap < 0.85) | (cap > 1.15)
rows = [[names[cell_of[i]], cyc[i], round(cap[i], 5), round(dev[i], 5), bool(failR[i]), bool(failB[i])] for i in np.where(outside)[0]]
write_csv("audit_a5_capacity_outside_0.85_1.15.csv", ["cell", "cycle", "capacity_Ah", "minus_median_of_4_neighbours", "fails_R", "fails_B"], rows)
print(f"  cycles below 0.85 Ah: {int((cap < 0.85).sum())}; above 1.15 Ah: {int((cap > 1.15).sum())}")
for r in rows:
    print(f"    {r[0][5:]} cycle {r[1]}: {r[2]} Ah (neighbours' median {r[2] - r[3]:.4f})  fails R {r[4]}, fails B {r[5]}")
n_rec = compact["n_record"].astype(int)[cell_of]
lab_of = compact["label"].astype(int)[cell_of]
extrap = (batch_of == 1) & (lab_of > n_rec)            # label beyond the record = extrapolated label
last20 = cyc > n_rec - 20
rows = [[names[cell_of[i]], cyc[i], bool(failR[i]), bool(failB[i]), round(bw[i], 5), round(cap[i], 5), round(dev[i], 5), bool(off[i]),
         bool(extrap[i] and last20[i])] for i in np.where(invalid)[0]]
write_csv("audit_a5_invalid_cycles_capacity.csv", ["cell", "cycle", "fails_R", "fails_B", "backward_Ah", "capacity_Ah", "minus_median_of_4_neighbours",
                                                   "more_than_0.005_off", "in_last_20_of_extrapolated_b1_cell"], rows)
print(f"  cycles failing R or B: {int(invalid.sum())}; of these, capacity more than 0.005 Ah from its 4 neighbours' median: {int((invalid & off).sum())}"
      f"  (fail R: {int((failR & off).sum())} of {int(failR.sum())}; fail B only: {int((failB & ~failR & off).sum())} of {int((failB & ~failR).sum())})")
print(f"    by group: b1 {int((invalid & off & (batch_of == 1)).sum())}, b2 without c40 {int((invalid & off & (batch_of == 2) & ~is40).sum())}, b2c40 {int((invalid & off & is40).sum())}")
io = np.where(invalid & off)[0]
print("    largest: " + "; ".join(f"{names[cell_of[i]][5:]}/{cyc[i]} {dev[i]:+.4f}" for i in io[np.argsort(-np.abs(dev[io]))][:12]))
print(f"  ALL kept cycles with capacity more than 0.005 Ah from its neighbours' median: {int(off.sum())} "
      f"(b1 {int((off & (batch_of == 1)).sum())}, b2 {int((off & (batch_of == 2)).sum())}); of these NOT failing R or B: {int((off & ~invalid).sum())}")
rows = [[names[cell_of[i]], cyc[i], round(cap[i], 5), round(dev[i], 5), bool(failR[i]), bool(failB[i]), bool(extrap[i] and last20[i])] for i in np.where(off)[0]]
write_csv("audit_a5_capacity_off_neighbours.csv", ["cell", "cycle", "capacity_Ah", "minus_median_of_4_neighbours", "fails_R", "fails_B", "in_last_20_of_extrapolated_b1_cell"], rows)
io = np.where(off & ~invalid)[0]
print("    not failing R or B, largest: " + "; ".join(f"{names[cell_of[i]][5:]}/{cyc[i]} {dev[i]:+.4f}" for i in io[np.argsort(-np.abs(dev[io]))][:15]))
ext_cells = sorted(set(names[cell_of[extrap]]), key=lambda s: int(s.split("c")[1]))
print(f"  batch 1 cells with an extrapolated label (label beyond the record): {len(ext_cells)}: {[s[5:] for s in ext_cells]}")
m = extrap & last20
print(f"    their last 20 recorded cycles: {int(m.sum())} cycles; failing R or B: {int((m & invalid).sum())}; capacity off its neighbours: {int((m & off).sum())}"
      f"; largest |deviation| {np.abs(dev[m]).max():.5f} Ah")
for i in np.where(m & (invalid | off))[0]:
    print(f"      {names[cell_of[i]][5:]} cycle {cyc[i]} (record ends at {n_rec[i]}): fails R {bool(failR[i])}, fails B {bool(failB[i])}, capacity {cap[i]:.4f}, off by {dev[i]:+.4f}")
m1 = (batch_of == 1) & last20
print(f"    last 20 recorded cycles of ALL batch 1 cells: failing R or B {int((m1 & invalid).sum())}; capacity off {int((m1 & off).sum())}")

print("\nA6. REFERENCE CYCLES 6-10")
inref = np.isin(cyc, REF_CYCLES)
rows = [[names[cell_of[i]], cyc[i], bool(failR[i]), bool(failB[i]), round(bw[i], 5), round(qmin[i], 4), round(qmax[i], 4)] for i in np.where(inref & invalid)[0]]
write_csv("audit_a6_reference_cycles.csv", ["cell", "cycle", "fails_R", "fails_B", "backward_Ah", "curve_min_Ah", "curve_max_Ah"], rows)
print(f"  reference cycles failing R: {int((inref & failR).sum())}; failing B at 0.02: {int((inref & failB).sum())}; largest backward movement in any reference cycle {bw[inref].max():.5f} Ah")
for r in rows:
    print(f"    {r[0][5:]} cycle {r[1]}: fails R {r[2]}, fails B {r[3]}, backward {r[4]} Ah, curve from {r[5]} to {r[6]} Ah")
print("  reference cycles above each backward level: " + " ".join(f"{th}: {int((inref & (bw > th)).sum())}" for th in THRESHOLDS))
# how far does the reference (median of 5) move if the failing cycle is left out?
for cname in sorted(set(r[0] for r in rows)):
    c = int(np.where(names == cname)[0][0]); a, b = cell_rows(compact, c)
    q5 = compact["qdlin"][a + 5:a + 10].astype(float); ok5 = ~invalid[a + 5:a + 10]
    full, clean = np.median(q5, axis=0), np.median(q5[ok5], axis=0)
    print(f"    {cname[5:]}: reference with all five vs without the failing one(s): largest difference {np.abs(full - clean).max():.5f} Ah, RMS {np.sqrt(np.mean((full - clean) ** 2)):.6f} Ah")

print("\nA7. CURVES THAT STOP EARLY: (full discharge capacity) - (last value of the curve), Ah")
gap = cap - last_val
rows = []
for g, m in GROUPS[:2] + GROUPS[4:5]:
    p = np.percentile(gap[m], [0.1, 1, 50, 99, 99.9])
    rows.append([g, *[round(float(x), 5) for x in p], round(float(gap[m].min()), 4), round(float(gap[m].max()), 4)])
    print(f"  {g:14s} p0.1 {p[0]:.4f} | p1 {p[1]:.4f} | p50 {p[2]:.4f} | p99 {p[3]:.4f} | p99.9 {p[4]:.4f} | min {gap[m].min():.3f} | max {gap[m].max():.3f}")
write_csv("audit_a7_gap_distribution.csv", ["group", "p0_1", "p1", "p50", "p99", "p99_9", "min", "max"], rows)
rows = []
for tag, idx in (("largest", np.argsort(-gap)[:10]), ("smallest", np.argsort(gap)[:10])):
    print(f"  10 {tag} gaps:")
    for i in idx:
        rows.append([tag, names[cell_of[i]], cyc[i], round(gap[i], 4), round(cap[i], 4), round(last_val[i], 4), bool(failR[i]), bool(failB[i])])
        print(f"    {names[cell_of[i]][5:]:6s} cycle {cyc[i]:4d}: gap {gap[i]:+10.4f} (capacity {cap[i]:.4f}, curve ends at {last_val[i]:.4f})  fails R {bool(failR[i])}, fails B {bool(failB[i])}")
write_csv("audit_a7_gap_extremes.csv", ["which", "cell", "cycle", "gap_Ah", "capacity_Ah", "curve_last_value_Ah", "fails_R", "fails_B"], rows)
for th in (0.08, 0.1, 0.15, 0.2, 0.5):
    m = (gap > th)
    print(f"  gap above {th}: {int(m.sum())} cycles, of which pass R and B: {int((m & ~invalid).sum())}"
          + (": " + "; ".join(f"{names[cell_of[i]][5:]}/{cyc[i]} ({gap[i]:.3f})" for i in np.where(m & ~invalid)[0][:12]) if (m & ~invalid).any() else ""))
m = gap < -0.01
print(f"  gap below -0.01 (curve ends ABOVE the full capacity): {int(m.sum())} cycles, of which pass R and B: {int((m & ~invalid).sum())}"
      + (": " + "; ".join(f"{names[cell_of[i]][5:]}/{cyc[i]} ({gap[i]:.3f})" for i in np.where(m & ~invalid)[0][:12]) if (m & ~invalid).any() else ""))
flag_idx = [int(compact["start"][np.where(names == n_)[0][0]]) + cy - 1 for n_, cy in INSPECTED_CYCLES]
for i in flag_idx:
    print(f"  the named cycle {names[cell_of[i]][5:]}/{cyc[i]}: curve min {qmin[i]:.4f}, max {qmax[i]:.4f}, backward {bw[i]:.4f}, capacity {cap[i]:.4f}, gap {gap[i]:.4f}; fails R {bool(failR[i])}, fails B {bool(failB[i])}")
print(f"  curves whose largest value is below 0.5 Ah: {int((qmax < 0.5).sum())}; curves that are flat (max - min < 0.01 Ah): {int((qmax - qmin < 0.01).sum())}")

print("\nA8. PHYSICS NUMBERS WITH R + B AT 0.02 APPLIED IN MEMORY ONLY")
keep = ~hit
print(f"  windows kept {int(keep.sum())} of {nW} (b1 {int((keep & (wbatch == 1)).sum())}, b2 {int((keep & (wbatch == 2)).sum())}); skipped {int(hit.sum())}")
rows = []
for bname, bm in (("batch 1", wbatch == 1), ("batch 2", wbatch == 2)):
    for j, pn in enumerate(W["physics_names"]):
        for tag, m in (("as built", bm), ("R + B at 0.02", bm & keep)):
            v = W["physics"][m, j]
            p = [v.min(), np.percentile(v, 1), np.percentile(v, 99), v.max()]
            rows.append([bname, str(pn), tag, int(m.sum()), *[float(f"{x:.6g}") for x in p]])
            print(f"  {bname} {str(pn):14s} {tag:14s} min {p[0]:12.6g} | p1 {p[1]:11.6g} | p99 {p[2]:11.6g} | max {p[3]:11.6g}")
write_csv("audit_a8_physics_ranges.csv", ["batch", "number", "rule", "windows", "min", "p1", "p99", "max"], rows)
# where the remaining extremes come from
for j, pn in enumerate(W["physics_names"]):
    v = np.where(keep, W["physics"][:, j], np.nan)
    lo, hi = int(np.nanargmin(v)), int(np.nanargmax(v))
    print(f"    {str(pn):14s} smallest at {names[wcell[lo]][5:]} t={int(W['t'][lo])}; largest at {names[wcell[hi]][5:]} t={int(W['t'][hi])}")

if "--no-raw" not in sys.argv:
    print("\nA4. CAUSE, FROM THE RAW READINGS (allow-list loader; one fresh process per cell)")
    print("  (i) the cycles asked for; columns are the cycles in the order listed")
    for cell, cycles in RAW_PICKS:
        subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--raw", cell, ",".join(map(str, cycles))], check=True)
    print("  (ii) the same signs counted over every kept cycle of the 84 development cells")
    import io as _io
    S = {}
    for c in range(n_cells):
        out = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--scan", names[c], str(n_keep[c])],
                             check=True, capture_output=True, text=True).stdout
        for r in csv.DictReader(_io.StringIO(out)):
            S[(r["cell"], int(r["cycle"]))] = r
    assert len(S) == N, (len(S), N)
    key = [(names[cell_of[i]], int(cyc[i])) for i in range(N)]
    sign = {s_: np.array([S[k_][s_] == "True" for k_ in key]) for s_ in SIGNS}
    fl_n = np.array([int(S[k_]["small_jumps_up_5mV_to_100mV_above_2.1V"]) for k_ in key])
    frozen = np.array([float(S[k_]["seconds_of_repeated_readings"]) for k_ in key])
    print(f"    raw values all finite in every kept cycle: {all(S[k_]['all_finite'] == 'True' for k_ in key)}; "
          f"cycles with time running backward: {sum(int(S[k_]['time_steps_backward']) > 0 for k_ in key)}")
    tback = np.array([int(S[k_]["time_steps_backward"]) for k_ in key])
    print(f"    cycles with time running backward, by class: fail R {int(((tback > 0) & failR).sum())}, fail B only {int(((tback > 0) & failB & ~failR).sum())}, "
          f"pass both {int(((tback > 0) & ~invalid).sum())}; b1 {int(((tback > 0) & (batch_of == 1)).sum())}, b2 {int(((tback > 0) & (batch_of == 2)).sum())}: "
          + "; ".join(f"{key[i][0][5:]}/{key[i][1]}" for i in np.where(tback > 0)[0]))
    print(f"    largest backward time step in any kept cycle: {max(float(S[k_]['largest_time_step_backward_s']) for k_ in key):.2e} s")
    interrupted = sign["restart"] | sign["counter_drop"] | sign["late_start"] | sign["stalled"]
    anysign = interrupted | sign["flicker"]
    cap_off_valid = off & ~invalid
    classes = (("fail R", failR), ("fail B only", failB & ~failR), ("pass R and B", ~invalid),
               ("pass R and B, capacity off its neighbours", cap_off_valid))
    rows = []
    for g, gm in (("batch 1", batch_of == 1), ("batch 2 without b2c40", (batch_of == 2) & ~is40), ("b2c40", is40)):
        for cl, cm in classes:
            m = gm & cm
            r = [g, cl, int(m.sum()), *[int((m & sign[s_]).sum()) for s_ in SIGNS], int((m & interrupted).sum()), int((m & ~anysign).sum())]
            rows.append(r)
            print(f"    {g:22s} {cl:42s} cycles {r[2]:6d} | restart {r[3]:4d} | counter drop {r[4]:4d} | late start {r[5]:4d} | stalled {r[6]:4d} | flicker {r[7]:4d} "
                  f"| any interruption {r[8]:4d} | no sign at all {r[9]:6d}")
    write_csv("audit_a4_signs_by_class.csv", ["group", "class", "cycles", *SIGNS, "any_interruption_(restart_counterdrop_latestart_stalled)", "no_sign"], rows)
    # every cycle that fails a check, is off in capacity, or shows a sign
    keepr = invalid | off | anysign | (tback > 0)
    rows = [[key[i][0], key[i][1], bool(failR[i]), bool(failB[i]), round(bw[i], 5), round(cap[i], 5), round(dev[i], 5),
             *[S[key[i]][f] for f in ("voltage_first_discharge_reading", "largest_voltage_jump_up_V", "voltage_before_that_jump_V",
                                      "capacity_at_that_jump_Ah", "small_jumps_up_5mV_to_100mV_above_2.1V", "largest_counter_step_down_Ah",
                                      "seconds_of_repeated_readings", "time_steps_backward", *SIGNS)]] for i in np.where(keepr)[0]]
    write_csv("audit_a4_cycles_with_signs.csv", ["cell", "cycle", "fails_R", "fails_B", "backward_Ah", "capacity_Ah", "capacity_minus_neighbours_median",
                                                 "voltage_first_discharge_reading", "largest_voltage_jump_up_V", "voltage_before_that_jump_V",
                                                 "capacity_at_that_jump_Ah", "small_jumps_up", "largest_counter_step_down_Ah",
                                                 "seconds_of_repeated_readings", "time_steps_backward", *SIGNS], rows)
    m = failR & ~anysign
    print("    fail R with no sign: " + ("; ".join(f"{k_[0][5:]}/{k_[1]}" for k_ in np.array(key, dtype=object)[m]) or "none"))
    m = failB & ~failR & ~is40 & ~anysign
    print(f"    fail B only (without b2c40) with no sign: {int(m.sum())}: " + "; ".join(f"{key[i][0][5:]}/{key[i][1]} (largest jump {S[key[i]]['largest_voltage_jump_up_V']} V at {S[key[i]]['voltage_before_that_jump_V']} V, small jumps {fl_n[i]}, backward {bw[i]:.4f})" for i in np.where(m)[0][:40]))
    m = interrupted & ~invalid
    print(f"    interrupted (restart, counter drop, late start or stalled) but PASSING R and B: {int(m.sum())} cycles; of these capacity off its neighbours: {int((m & off).sum())}")
    for i in np.where(m)[0]:
        print(f"      {key[i][0][5:]}/{key[i][1]}: " + ", ".join(s_ for s_ in SIGNS if sign[s_][i]) + f"; jump {S[key[i]]['largest_voltage_jump_up_V']} V from {S[key[i]]['voltage_before_that_jump_V']} V at {S[key[i]]['capacity_at_that_jump_Ah']} Ah; "
              f"counter drop {S[key[i]]['largest_counter_step_down_Ah']}; repeated readings {S[key[i]]['seconds_of_repeated_readings']} s; first reading {S[key[i]]['voltage_first_discharge_reading']} V; backward {bw[i]:.5f}; capacity {cap[i]:.4f} ({dev[i]:+.4f} vs neighbours)")
    print("    counter drops: capacity error against the neighbours (Ah):")
    m = sign["counter_drop"]
    print(f"      {int(m.sum())} cycles; median counter step down {np.median([float(S[key[i]]['largest_counter_step_down_Ah']) for i in np.where(m)[0]]):.4f}; median capacity deviation {np.median(dev[m]):+.4f}; of these capacity off by more than 0.005: {int((m & off).sum())}")
    m = sign["restart"] & ~sign["counter_drop"]
    print(f"      restart without a counter drop: {int(m.sum())} cycles; capacity off by more than 0.005: {int((m & off).sum())}; median deviation {np.median(dev[m]):+.5f}")
    m = sign["stalled"] & ~sign["restart"] & ~sign["counter_drop"] & ~sign["late_start"]
    print(f"      stalled only: {int(m.sum())} cycles; capacity off by more than 0.005: {int((m & off).sum())}; median deviation {np.median(dev[m]):+.5f}; "
          f"fail R {int((m & failR).sum())}, fail B only {int((m & failB & ~failR).sum())}, pass both {int((m & ~invalid).sum())}; seconds stalled min {frozen[m].min():.0f}, median {np.median(frozen[m]):.0f}, max {frozen[m].max():.0f}")
    print(f"      seconds of repeated readings over all kept cycles: exactly 0 in {int((frozen == 0).sum())}; between 0 and 10 s in {int(((frozen > 0) & (frozen <= 10)).sum())}; above 10 s in {int((frozen > 10).sum())}")
    m = sign["late_start"] & ~sign["restart"] & ~sign["counter_drop"]
    print(f"      late start only: {int(m.sum())} cycles; capacity off by more than 0.005: {int((m & off).sum())}; median deviation {np.median(dev[m]):+.5f}")
    print("    cycle numbers of the interruptions, batch 2: " + ranges(sorted(set(cyc[interrupted & (batch_of == 2)]))))
    print("    cycle numbers of the interruptions, batch 1: " + ranges(sorted(set(cyc[interrupted & (batch_of == 1)]))))
    print("    b2c40, voltage flicker:")
    a, b = cell_rows(compact, c40)
    f40 = fl_n[a:b]
    print(f"      small upward jumps per cycle: invalid cycles median {np.median(f40[invalid[a:b]]):.0f} (min {f40[invalid[a:b]].min()}, max {f40[invalid[a:b]].max()}); "
          f"valid cycles median {np.median(f40[~invalid[a:b]]):.0f} (max {f40[~invalid[a:b]].max()}); valid cycles with at least one: {int((f40[~invalid[a:b]] > 0).sum())} of {int((~invalid[a:b]).sum())}")
    oth = (batch_of == 2) & ~is40
    print(f"      other 42 batch 2 cells: cycles with at least one small upward jump: {int((fl_n[oth] > 0).sum())} of {int(oth.sum())}; with 3 or more: {int((fl_n[oth] >= 3).sum())}")
    b1m = batch_of == 1
    print(f"      batch 1: cycles with at least one: {int((fl_n[b1m] > 0).sum())} of {int(b1m.sum())}; with 3 or more: {int((fl_n[b1m] >= 3).sum())}")
    rows = []
    for c in range(n_cells):
        a2, b2 = cell_rows(compact, c)
        rows.append([names[c], int(compact["batch"][c]), b2 - a2, int(invalid[a2:b2].sum()), *[int(sign[s_][a2:b2].sum()) for s_ in SIGNS],
                     int((fl_n[a2:b2] > 0).sum()), int(off[a2:b2].sum()), int((off & ~invalid)[a2:b2].sum())])
    write_csv("audit_a4_signs_by_cell.csv", ["cell", "batch", "kept_cycles", "fail_R_or_B", *SIGNS, "cycles_with_a_small_jump_up", "capacity_off_neighbours", "capacity_off_but_pass_R_and_B"], rows)
    top = sorted(rows, key=lambda r: -r[9])[:6]
    print("    cells with most cycles showing a small upward voltage jump: " + "; ".join(f"{r[0][5:]} {r[9]}/{r[2]}" for r in top))
    top = sorted(rows, key=lambda r: -r[11])[:6]
    print("    cells with most capacity values off their neighbours while passing R and B: " + "; ".join(f"{r[0][5:]} {r[11]}" for r in top))
    print("    extra numbers for the decisions (in memory only):")
    hit_s = windows_hit(invalid | interrupted)
    print(f"      R + B at 0.02 plus 'any interruption sign in the raw readings' (restart, counter drop, late start, stalled): invalid cycles {int((invalid | interrupted).sum())}; windows skipped {int(hit_s.sum())} "
          f"({int(hit_s.sum()) - int(hit.sum())} more than R + B alone); windows left {nW - int(hit_s.sum())}")
    not40 = wcell != c40
    print(f"      if b2c40 is left out altogether: windows left under R + B at 0.02: {int((~hit & not40).sum())} in 83 cells "
          f"(b1 {int((~hit & not40 & (wbatch == 1)).sum())}, b2 {int((~hit & not40 & (wbatch == 2)).sum())}); with the interruption sign too: {int((~hit_s & not40).sum())}")
    for th in (0.01, 0.05):
        h2 = windows_hit(failR | (bw > th))
        print(f"      same, with B at {th}: {int((~h2 & not40).sum())} windows left")
    c0 = int(np.where(names == "MATR_b1c0")[0][0]); a, b = cell_rows(compact, c0)
    o0 = cyc[a:b][(off & ~invalid)[a:b]]
    print(f"      b1c0: kept cycles {b - a}; capacity off its neighbours while passing R and B: {len(o0)} cycles, between cycle {o0.min()} and {o0.max()} "
          f"(by more than 0.01 Ah: {int((np.abs(dev[a:b]) > 0.01).sum())}; more than 0.02: {int((np.abs(dev[a:b]) > 0.02).sum())}); "
          f"windows of b1c0 containing at least one: {int(((off & ~invalid)[wrows].any(axis=1) & (wcell == c0)).sum())} of {int((wcell == c0).sum())}")
    oo = off & ~invalid & (cell_of != c0)
    print(f"      other cells: capacity off its neighbours while passing R and B: {int(oo.sum())} cycles in {len(set(cell_of[oo]))} cells; windows containing one: {int(oo[wrows].any(axis=1).sum())}")
