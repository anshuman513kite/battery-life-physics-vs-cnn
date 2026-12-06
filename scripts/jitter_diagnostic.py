"""Jitter diagnostic (decision 3 of 11 Nov 2026). Changes nothing in the design.

"Jitter" = how far one cycle's curve sits from the slow trend of its own cell.
Trend at cycle k = point-by-point median of the 11 raw curves k-5 ... k+5.
Residual r_k = curve_k - trend_k.  (The centred trend is used only to MEASURE.)

(a) What the jitter looks like:
    - pattern in time: autocorrelation of the signed shift at lags 1-6;
    - shape: how much of r_k is explained by a slide along the voltage ruler
      (r ~ delta * d(trend)/dV), by a scale change (r ~ b * trend), or neither;
    - where on the ruler it sits;
    - whether the slide follows anything recorded in the cycle (needs raw files).
(b) Does a trailing median over the last 3 or 5 cycles (cycles <= t only) fix it?
    error_k = RMS(smoothed_k - trend_k), by batch and life stage.
(c) Figure: the "spread" number against cycle, 2 batch 1 and 2 batch 2 cells,
    with and without smoothing.
Cycles whose own curve is corrupted (any mark outside [-0.05, 1.2] Ah, or more
than 0.02 Ah of backward movement along the ruler) are left out of (a) and
reported separately in (b).
-> results/jitter_by_cell.csv, figures/jitter_spread_smoothing.png
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plot_style import AQUA, BLUE, ORANGE, plt  # noqa: E402
from projecte.curves import cell_rows, load_compact, reference_curve, trailing_median  # noqa: E402
from projecte.io import RAW_DIR, V_GRID, load_cell  # noqa: E402

compact = load_compact()
PLATEAU = (V_GRID <= 3.4) & (V_GRID >= 3.0)
BANDS = {"3.6-3.4 V": V_GRID > 3.4, "3.4-3.0 V": PLATEAU, "3.0-2.0 V": V_GRID < 3.0}


def rms(a, axis=-1):
    return np.sqrt(np.mean(np.square(a), axis=axis))


def centred_median(x, half=5):
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(x[max(0, i - half): i + half + 1], axis=0)
    return out


def corrupted(q):
    d = np.diff(q, axis=1)
    return ((q > 1.2) | (q < -0.05)).any(axis=1) | (np.where(d < 0, -d, 0).sum(axis=1) > 0.02)


def cycle_covariates(raw):
    """Things recorded in each cycle that might move the curve along the voltage ruler."""
    out = []
    for c in raw["cycle_data"]:
        I = np.asarray(c["current_in_A"]); V = np.asarray(c["voltage_in_V"])
        T = np.asarray(c["temperature_in_C"]); t = np.asarray(c["time_in_s"])
        cc = np.where(I < -3.5)[0]            # the constant-current part of the discharge (about -4.4 A)
        ch = np.where(I > 0.05)[0]
        if len(cc) < 5 or len(ch) < 5:
            out.append([np.nan] * 8); continue
        k0 = cc[0]
        before = ch[ch < k0]
        out.append([T[cc].mean(), T[k0], T.max(), I[cc].mean(), len(cc), t[cc[-1]] - t[k0],
                    (t[k0] - t[before[-1]]) if len(before) else np.nan, V[k0 - 1]])
    return np.array(out, dtype=float)


COV = ["temperature, mean during discharge", "temperature at start of discharge", "temperature, cycle maximum",
       "discharge current, mean", "number of readings in discharge", "discharge duration",
       "rest time before discharge", "voltage just before discharge"]

rows, acf_all, cov_all, stage_err, corrupt_err, rough = [], {1: [], 2: []}, {1: [], 2: []}, [], [], []
spread_store = {}
temp_wobble, temp_acf = {1: [], 2: []}, {1: [], 2: []}
PLOT_CELLS = ["MATR_b1c6", "MATR_b1c30", "MATR_b2c17", "MATR_b2c30"]
for c, cell in enumerate(compact["cell_id"]):
    a, b = cell_rows(compact, c)
    batch = int(compact["batch"][c])
    q = compact["qdlin"][a:b].astype(np.float64)
    n = len(q)
    bad = corrupted(q)
    trend = centred_median(q)
    idx = np.arange(15, n - 5)
    ok = idx[~bad[idx]]
    ok = ok[((q[ok] - trend[ok]) ** 2).sum(1) > 0]   # a curve identical to its trend has no jitter to describe
    r = q[ok] - trend[ok]
    g = np.gradient(trend[ok], V_GRID, axis=1)            # d(trend)/dV
    delta = (r * g).sum(1) / (g * g).sum(1)                 # slide along the ruler, volts
    scale = (r * trend[ok]).sum(1) / (trend[ok] ** 2).sum(1)
    ss = (r ** 2).sum(1)
    r2_shift = 1 - ((r - delta[:, None] * g) ** 2).sum(1) / ss
    r2_scale = 1 - ((r - scale[:, None] * trend[ok]) ** 2).sum(1) / ss
    r2_both = np.empty(len(ok))
    for i in range(len(ok)):
        A = np.column_stack([g[i], trend[ok][i]])
        coef, res, *_ = np.linalg.lstsq(A, r[i], rcond=None)
        r2_both[i] = 1 - ((r[i] - A @ coef) ** 2).sum() / ss[i]
    w = ss / ss.sum()                                       # weight by size, so big jitters count most
    band = {k: float(((r[:, m] ** 2).sum(1)).sum() / ss.sum()) for k, m in BANDS.items()}
    # pattern in time: autocorrelation of the slide, on runs of consecutive good cycles
    full = np.full(n, np.nan); full[ok] = delta
    acf = []
    for lag in range(1, 7):
        x, y = full[:-lag], full[lag:]
        m = np.isfinite(x) & np.isfinite(y)
        acf.append(np.corrcoef(x[m], y[m])[0, 1])
    acf_all[batch].append(acf)
    # covariates from the raw file (one cell at a time)
    raw = load_cell(os.path.join(RAW_DIR, f"{cell}.pkl"))
    cov = cycle_covariates(raw)[:n]
    del raw
    cov_res = cov - centred_median(cov)                     # remove each covariate's own slow trend
    cors = []
    for j in range(cov.shape[1]):
        x = cov_res[ok, j]; m = np.isfinite(x) & (np.abs(x - np.nanmedian(x)) < 8 * (np.nanstd(x) + 1e-12))
        cors.append(np.corrcoef(x[m], delta[m])[0, 1] if m.sum() > 20 and np.nanstd(x[m]) > 0 else np.nan)
    cov_all[batch].append(cors)
    tres = cov_res[ok, 1]
    temp_wobble[batch].append(float(np.nanstd(tres)))
    tfull = np.full(n, np.nan); tfull[ok] = tres
    temp_acf[batch].append([np.corrcoef(tfull[:-l][np.isfinite(tfull[:-l]) & np.isfinite(tfull[l:])], tfull[l:][np.isfinite(tfull[:-l]) & np.isfinite(tfull[l:])])[0, 1] for l in range(1, 7)])
    # (b) smoothing
    variants = {1: q, 3: trailing_median(q, 3), 5: trailing_median(q, 5)}
    err = {k: rms(v - trend) for k, v in variants.items()}
    label = int(compact["label"][c])
    stages = {"cycles 60 to 100 before the end": ok[(ok >= 59) & (ok < n - 100)], "last 100 cycles": ok[ok >= n - 100]}
    for sname, ii in stages.items():
        if len(ii) > 10:
            stage_err.append((batch, sname, *[float(np.median(err[k][ii])) for k in (1, 3, 5)]))
    cb = np.where(bad[15:n - 5])[0] + 15
    for i in cb:
        corrupt_err.append((str(cell), batch, int(i + 1), *[float(err[k][i]) for k in (1, 3, 5)]))
    ref = reference_curve(q, compact["cycle"][a:b])
    sp = {k: np.log10(np.var(v - ref, axis=1)[14:]) for k, v in variants.items()}   # cycles 15 onward
    good = ~bad[14:]
    rough.append((batch, *[float(np.mean(np.abs(np.diff(sp[k]))[good[1:] & good[:-1]])) for k in (1, 3, 5)]))
    if str(cell) in PLOT_CELLS:
        spread_store[str(cell)] = (np.arange(15, n + 1), sp, label)
    rows.append({"cell": str(cell), "batch": batch, "cycles_used": len(ok), "corrupted_cycles": int(bad.sum()),
                 "jitter_rms_mah": round(1000 * float(np.median(np.sqrt(ss / q.shape[1]))), 3),
                 "slide_typical_mv": round(1000 * float(np.median(np.abs(delta))), 3),
                 "r2_slide": round(float((w * r2_shift).sum()), 3), "r2_scale": round(float((w * r2_scale).sum()), 3),
                 "r2_both": round(float((w * r2_both).sum()), 3),
                 **{f"share_{k}": round(v, 3) for k, v in band.items()},
                 **{f"acf_lag{l}": round(float(acf[l - 1]), 3) for l in range(1, 7)},
                 **{f"cor_{COV[j]}": round(float(cors[j]), 3) for j in range(len(COV))}})

with open(os.path.join(ROOT, "results", "jitter_by_cell.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def med(key, b):
    return np.median([r[key] for r in rows if r["batch"] == b])


print("(a) WHAT THE JITTER LOOKS LIKE  (medians over cells; batch 1 | batch 2)")
print(f"  size of jitter, RMS over the ruler (mAh):   {med('jitter_rms_mah', 1):.2f} | {med('jitter_rms_mah', 2):.2f}")
print(f"  typical slide along the ruler (mV):         {med('slide_typical_mv', 1):.2f} | {med('slide_typical_mv', 2):.2f}")
for k, lab in (("r2_slide", "explained by a slide along the ruler"), ("r2_scale", "explained by a scale change"), ("r2_both", "explained by both together")):
    print(f"  share of jitter {lab:38s} {100 * med(k, 1):.0f}% | {100 * med(k, 2):.0f}%")
for k in BANDS:
    print(f"  share of jitter located at {k:27s} {100 * med('share_' + k, 1):.0f}% | {100 * med('share_' + k, 2):.0f}%")
print("  pattern in time: correlation of the slide with itself 1..6 cycles later")
for b in (1, 2):
    print(f"    batch {b}: {np.round(np.nanmedian(np.array(acf_all[b]), axis=0), 2).tolist()}")
print("  does the slide follow something recorded in the cycle? correlation, median over cells (share of cells with |r| > 0.5)")
for j, name in enumerate(COV):
    v1 = np.array(cov_all[1])[:, j]; v2 = np.array(cov_all[2])[:, j]
    print(f"    {name:38s} b1 {np.nanmedian(v1):+.2f} ({100 * np.nanmean(np.abs(v1) > 0.5):.0f}%) | b2 {np.nanmedian(v2):+.2f} ({100 * np.nanmean(np.abs(v2) > 0.5):.0f}%)")

print(f"  cycle-to-cycle wobble of the temperature at start of discharge (deg C, median over cells): b1 {np.median(temp_wobble[1]):.2f} | b2 {np.median(temp_wobble[2]):.2f}")
for b in (1, 2):
    print(f"    its pattern in time, batch {b}: {np.round(np.nanmedian(np.array(temp_acf[b]), axis=0), 2).tolist()}")
print("\n(b) DOES A TRAILING MEDIAN FIX IT?  distance from the slow trend, mAh, median over cells: raw | last 3 | last 5")
for sname in ("cycles 60 to 100 before the end", "last 100 cycles"):
    for b in (1, 2):
        v = np.array([s[2:] for s in stage_err if s[0] == b and s[1] == sname]) * 1000
        print(f"  {sname:32s} batch {b}: {np.median(v[:, 0]):.2f} | {np.median(v[:, 1]):.2f} | {np.median(v[:, 2]):.2f}"
              f"     worst cell: {v[:, 0].max():.2f} | {v[:, 1].max():.2f} | {v[:, 2].max():.2f}")
ce = np.array([x[3:] for x in corrupt_err]) * 1000
iso = np.array([x[0] != "MATR_b2c40" for x in corrupt_err])
print(f"  corrupted cycles ({len(ce)}; {int((~iso).sum())} of them in b2c40): median distance  raw {np.median(ce[:, 0]):.1f} | last 3 {np.median(ce[:, 1]):.2f} | last 5 {np.median(ce[:, 2]):.2f} mAh")
print(f"    outside b2c40 ({int(iso.sum())}): raw {np.median(ce[iso, 0]):.1f} | {np.median(ce[iso, 1]):.2f} | {np.median(ce[iso, 2]):.2f};  worst {ce[iso, 0].max():.0f} | {ce[iso, 1].max():.2f} | {ce[iso, 2].max():.2f}")
print(f"    b2c40 only     ({int((~iso).sum())}): raw {np.median(ce[~iso, 0]):.1f} | {np.median(ce[~iso, 1]):.2f} | {np.median(ce[~iso, 2]):.2f};  worst {ce[~iso, 0].max():.0f} | {ce[~iso, 1].max():.2f} | {ce[~iso, 2].max():.2f}")
ro = np.array(rough)
for b in (1, 2):
    v = ro[ro[:, 0] == b, 1:]
    print(f"  average change of the spread number from one cycle to the next, batch {b}: raw {np.median(v[:, 0]):.4f} | last 3 {np.median(v[:, 1]):.4f} | last 5 {np.median(v[:, 2]):.4f}")

# (c) figure
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
for ax, cell in zip(axes.ravel(), PLOT_CELLS):
    cyc, sp, label = spread_store[cell]
    for k, col, name, lw in ((1, BLUE, "single cycle (as approved)", 1.0), (3, ORANGE, "median of last 3", 1.3), (5, AQUA, "median of last 5", 1.3)):
        ax.plot(cyc, sp[k], color=col, lw=lw, label=name)
    lo, hi = np.percentile(sp[5], [0.5, 99.5])
    ax.set_ylim(lo - 0.6, hi + 0.6)
    ax.set_title(f"{cell[5:]} (batch {cell[6]}, end of life at cycle {label})")
    ax.set_xlabel("Cycle"); ax.set_ylabel("spread (log10 of variance)")
axes[0, 0].legend(loc="lower right")
fig.suptitle('The "spread" number against cycle, with and without a trailing median', x=0.01, ha="left", fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(os.path.join(ROOT, "figures", "jitter_spread_smoothing.png")); plt.close(fig)
print("\n(c) wrote figures/jitter_spread_smoothing.png")
