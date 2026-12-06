"""Data-quality inventory of the 84 development cells (batches 1 and 2 only).

Each cell is loaded in its own child process, one at a time, so peak RAM is
measured per cell and memory is freed between cells. Batches 3 and 4 are
sealed: the cell list is built from b1/b2 file names only, and the labels
file is filtered to b1/b2 keys immediately after parsing, before anything is
printed or stored.

Usage:
  python -I scripts/dev_inventory.py              # all 84 cells -> results/dev_cell_inventory.csv
  python -I scripts/dev_inventory.py --one PATH   # one cell, prints a JSON row
"""
import csv
import json
import os
import re
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "MATR")
LABELS_ZIP = os.path.join(ROOT, "data", "zenodo_labels", "Life labels.zip")
OUT = os.path.join(ROOT, "results", "dev_cell_inventory.csv")
DEV_RE = re.compile(r"^MATR_b([12])c(\d+)\.pkl$")
EOL_AH = 0.8 * 1.1  # 80 % of nominal 1.1 Ah


def dev_labels():
    """Return {file name: cycle life} for b1/b2 only. Other rows are dropped at once."""
    raw = json.loads(zipfile.ZipFile(LABELS_ZIP).read("Life labels/MATR_labels.json"))
    kept = {k: v for k, v in raw.items() if DEV_RE.match(k)}
    del raw
    return kept


def one_cell(path):
    import numpy as np
    import resource

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from inspect_cell import SafeUnpickler

    if not DEV_RE.match(os.path.basename(path)):
        sys.exit("Refusing: only batch 1 and 2 files are allowed here.")
    with open(path, "rb") as f:
        d = SafeUnpickler(f).load()
    cy = d["cycle_data"]
    cn = np.array([c["cycle_number"] for c in cy])
    npts = np.array([len(c["voltage_in_V"]) for c in cy])
    qd = np.array([max(c["discharge_capacity_in_Ah"]) if c["discharge_capacity_in_Ah"] else np.nan for c in cy])
    ir = np.array([c["internal_resistance_in_ohm"] for c in cy], dtype=float)
    qdlin_len = np.array([len(c["Qdlin"]) for c in cy])
    qdlin_bad = sum(1 for c in cy if not np.all(np.isfinite(np.asarray(c["Qdlin"], dtype=float))))
    raw_bad = 0
    t_nonmono = 0
    tmax = []
    for c in cy:
        arrs = [np.asarray(c[k], dtype=float) for k in
                ("current_in_A", "voltage_in_V", "charge_capacity_in_Ah",
                 "discharge_capacity_in_Ah", "time_in_s", "temperature_in_C")]
        if not all(np.all(np.isfinite(a)) for a in arrs):
            raw_bad += 1
        if np.any(np.diff(arrs[4]) < 0):
            t_nonmono += 1
        tmax.append(np.nanmax(arrs[5]) if arrs[5].size else np.nan)
    # cycles with far fewer points than their neighbours (< 50 % of an 11-cycle running median)
    pad = np.pad(npts, 5, mode="edge")
    runmed = np.array([np.median(pad[i:i + 11]) for i in range(len(npts))])
    short = np.where(npts < 0.5 * runmed)[0]
    # capacity outliers: max discharge capacity > 0.05 Ah away from its 11-cycle running median
    qpad = np.pad(qd, 5, mode="edge")
    qmed = np.array([np.nanmedian(qpad[i:i + 11]) for i in range(len(qd))])
    qjump = np.where(np.abs(qd - qmed) > 0.05)[0]
    below = np.where(qd < EOL_AH)[0]
    qdlin_max = np.array([np.nanmax(np.asarray(c["Qdlin"], dtype=float)) for c in cy])
    qdlin_dead = np.where(qdlin_max < 0.5)[0]  # curve far below any real capacity (>= ~0.82 Ah here)
    qdlin_gap = qd - qdlin_max  # capacity not covered by the 1000-point curve
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    row = {
        "cell": os.path.basename(path)[:-4],
        "batch": int(DEV_RE.match(os.path.basename(path))[1]),
        "file_mb": round(os.path.getsize(path) / 1e6, 1),
        "cycles_in_file": len(cy),
        "first_cycle_number": int(cn.min()),
        "last_cycle_number": int(cn.max()),
        "cycle_number_gaps": int(cn.max() - cn.min() + 1 - len(np.unique(cn))),
        "cycle_number_nonincreasing": int(np.sum(np.diff(cn) <= 0)),
        "qd_first_ah": round(float(qd[0]), 4),
        "qd_second_ah": round(float(qd[1]), 4) if len(qd) > 1 else "",
        "qd_last_ah": round(float(qd[-1]), 4),
        "qd_max_ah": round(float(np.nanmax(qd)), 4),
        "first_cycle_below_0p88_ah": int(cn[below[0]]) if below.size else "",
        "n_cycles_below_0p88_ah": int(below.size),
        "ir_zero_cycles": int(np.sum(ir == 0)),
        "ir_zero_cycle_numbers": " ".join(str(int(cn[i])) for i in np.where(ir == 0)[0][:10]),
        "ir_nonfinite_cycles": int(np.sum(~np.isfinite(ir))),
        "ir_median_ohm": round(float(np.median(ir[ir > 0])), 5),
        "qdlin_dead_cycles": int(qdlin_dead.size),
        "qdlin_dead_cycle_numbers": " ".join(str(int(cn[i])) for i in qdlin_dead[:10]),
        "qd_minus_qdlin_end_median_ah": round(float(np.median(qdlin_gap)), 4),
        "qdlin_nonfinite_cycles": int(qdlin_bad),
        "qdlin_len_not_1000": int(np.sum(qdlin_len != 1000)),
        "raw_nonfinite_cycles": int(raw_bad),
        "time_nonmonotonic_cycles": int(t_nonmono),
        "pts_min": int(npts.min()),
        "pts_median": int(np.median(npts)),
        "pts_max": int(npts.max()),
        "short_cycles": int(short.size),
        "short_cycle_numbers": " ".join(str(int(cn[i])) for i in short[:10]),
        "qd_jump_cycles": int(qjump.size),
        "qd_jump_cycle_numbers": " ".join(str(int(cn[i])) for i in qjump[:10]),
        "temp_max_c": round(float(np.nanmax(tmax)), 1),
        "peak_ram_mb": round(peak_mb, 1),
    }
    print(json.dumps(row))


def main():
    labels = dev_labels()
    files = sorted((f for f in os.listdir(DATA) if DEV_RE.match(f)),
                   key=lambda f: tuple(int(x) for x in DEV_RE.match(f).groups()))
    assert len(files) == 84, len(files)
    rows = []
    t0 = time.time()
    for i, f in enumerate(files, 1):
        out = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--one",
                              os.path.join(DATA, f)], capture_output=True, text=True, check=True)
        row = json.loads(out.stdout.strip().splitlines()[-1])
        life = labels.get(f, "")
        row["labelled_cycle_life"] = life
        row["file_minus_label"] = row["cycles_in_file"] - life if life != "" else ""
        rows.append(row)
        print(f"[{i:2d}/84] {row['cell']} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cols = ["cell", "batch", "file_mb", "cycles_in_file", "labelled_cycle_life", "file_minus_label"] + \
        [k for k in rows[0] if k not in ("cell", "batch", "file_mb", "cycles_in_file",
                                         "labelled_cycle_life", "file_minus_label")]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows) in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        one_cell(sys.argv[2])
    else:
        main()
