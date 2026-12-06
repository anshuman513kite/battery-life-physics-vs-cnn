"""Step 4C, R4: evaluation-only flags, one row per window -> data/compact/dev_window_flags.npz.

These flags are NOT validity checks and are NEVER model inputs (decision D7).
They exist only to re-score finished models on subsets of the test windows.

  cap_off_neighbours  the window contains a cycle whose capacity value is more than
                      0.005 Ah from the median of its 4 neighbours (t-2, t-1, t+1, t+2
                      of the same cell; fewer at the two ends) - the Step 4B A5 definition.
                      It looks at later cycles, which is why it can only be a flag.
  interruption_sign   the window contains a cycle listed in
                      results/audit_a4_cycles_with_signs.csv with a restart, a counter
                      step down, a late start or a stalled log (the A4 "any interruption").
  valid_at_B0005      every cycle of the window passes R, B at 0.005 Ah and E (D3).
  cell_is_b1c0        the window belongs to b1c0 (its counter is unreliable; Q1).
  label_on_dip        the window belongs to a cell whose label cycle sits on a one-cycle
                      dip (Desk 2 D1; Step 4C Q2 rule, in projecte/flags.py; added in
                      Step 5A-2). Found by the rule; no cell is named for it.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from projecte.curves import cell_rows, load_compact  # noqa: E402
from projecte.flags import label_on_dip  # noqa: E402
from projecte.io import WINDOWS  # noqa: E402
from projecte.validity import B_TOL_SENSITIVITY, cycle_checks  # noqa: E402

FLAGS = os.path.join(ROOT, "data", "compact", "dev_window_flags.npz")
SIGNS_CSV = os.path.join(ROOT, "results", "audit_a4_cycles_with_signs.csv")
INTERRUPTION_SIGNS = ("restart", "counter_drop", "late_start", "stalled")
FLAG_CELL = "MATR_b1c0"   # a flag for re-scoring, not an exclusion
FLAG_NAMES = ("cap_off_neighbours", "interruption_sign", "valid_at_B0005", "cell_is_b1c0", "label_on_dip")


def main():
    compact = load_compact()
    with np.load(WINDOWS, allow_pickle=False) as z:
        W = {k: z[k] for k in ("rows", "cell_idx", "t")}
    names = [str(x) for x in compact["cell_id"]]
    N = int(compact["start"][-1])
    cap = compact["capacity"].astype(np.float64)

    off = np.zeros(N, bool); valid5 = np.zeros(N, bool)
    for c in range(len(names)):
        a, b = cell_rows(compact, c)
        x = cap[a:b]
        for i in range(len(x)):
            nb = [x[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(x)]
            off[a + i] = abs(x[i] - np.median(nb)) > 0.005
        valid5[a:b] = cycle_checks(compact["qdlin"][a:b], compact["capacity"][a:b], tol=B_TOL_SENSITIVITY)["valid"]

    sign = np.zeros(N, bool)
    with open(SIGNS_CSV) as fh:
        for r in csv.DictReader(fh):
            if any(r[s] == "True" for s in INTERRUPTION_SIGNS):
                c = names.index(r["cell"])
                sign[int(compact["start"][c]) + int(r["cycle"]) - 1] = True

    dip_cell = np.array([label_on_dip(cap[slice(*cell_rows(compact, c))], compact["label"][c], compact["n_record"][c])
                         for c in range(len(names))])

    rows = W["rows"]
    flags = {
        "cap_off_neighbours": off[rows].any(axis=1),
        "interruption_sign": sign[rows].any(axis=1),
        "valid_at_B0005": valid5[rows].all(axis=1),
        "cell_is_b1c0": W["cell_idx"] == names.index(FLAG_CELL),
        "label_on_dip": dip_cell[W["cell_idx"]],
    }
    np.savez(FLAGS, cell_idx=W["cell_idx"], t=W["t"], flag_names=np.array(FLAG_NAMES), **flags)
    n = len(rows)
    print(f"flags for {n} windows -> {FLAGS} ({os.path.getsize(FLAGS):,} bytes)")
    print(f"  cycles (all 84 cells' kept cycles): capacity off neighbours {int(off.sum())}; interruption sign {int(sign.sum())}; "
          f"valid at B 0.005 {int(valid5.sum())} of {N}")
    b = compact["batch"][W["cell_idx"]]
    for k in FLAG_NAMES:
        v = flags[k]
        print(f"  {k:20s} windows True {int(v.sum()):6d} ({100 * v.mean():5.2f}%)  batch 1 {int(v[b == 1].sum()):6d}  batch 2 {int(v[b == 2].sum()):6d}")
    o = flags["cap_off_neighbours"]; m = flags["cell_is_b1c0"]
    dc = np.unique(W["cell_idx"][flags["label_on_dip"]])
    print(f"  label_on_dip: {len(dc)} cells in windows (batch 1: {int((compact['batch'][dc] == 1).sum())}, batch 2: {int((compact['batch'][dc] == 2).sum())})")
    print(f"  cap_off_neighbours inside b1c0: {int((o & m).sum())} of {int(m.sum())}; outside b1c0: {int((o & ~m).sum())}")


if __name__ == "__main__":
    main()
