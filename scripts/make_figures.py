"""B7: sanity figures for one cell (MATR_b1c6) -> figures/."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plot_style import BLUE, INK2, MUTED, SEQ_BLUE, plt  # noqa: E402
from projecte.curves import cell_difference_curves, cell_rows, load_compact, reference_curve  # noqa: E402
from projecte.io import V_GRID, WINDOWS  # noqa: E402

CELL = "MATR_b1c6"
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
compact = load_compact()
c = compact["cell_id"].tolist().index(CELL)
a, b = cell_rows(compact, c)
label = int(compact["label"][c])
curves = compact["qdlin"][a:b].astype(float)
ref = reference_curve(curves, compact["cycle"][a:b])
diff = cell_difference_curves(compact, c)
cycles = [60, 200, 350, 500, label]

# (a) discharge curves
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(ref, V_GRID, color=MUTED, lw=1.5, ls="--", label="reference (median of cycles 6-10)")
for col, cy in zip(SEQ_BLUE, cycles):
    ax.plot(curves[cy - 1], V_GRID, color=col, label=f"cycle {cy}")
ax.set_xlabel("Charge that has come out so far (Ah)")
ax.set_ylabel("Voltage (V)")
ax.set_title(f"{CELL}: discharge curves across its life (end of life = cycle {label})")
ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "b1c6_a_discharge_curves.png")); plt.close(fig)

# (b) difference curves on the fixed voltage ruler
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.axhline(0, color=MUTED, lw=1)
for col, cy in zip(SEQ_BLUE, cycles):
    ax.plot(V_GRID, diff[cy - 1], color=col, label=f"cycle {cy}")
    i = int(np.argmin(diff[cy - 1]))
ax.set_xlim(3.6, 2.0)
ax.set_xlabel("Voltage mark on the ruler (V), from 3.6 down to 2.0")
ax.set_ylabel("Curve minus reference (Ah)")
ax.set_title(f"{CELL}: difference curves (same cycles)")
ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "b1c6_b_difference_curves.png")); plt.close(fig)

# (c) the five physics numbers against cycle: small multiples, one y-axis each
with np.load(WINDOWS, allow_pickle=False) as z:
    m = z["cell_idx"] == c
    t, P, names = z["t"][m], z["physics"][m], [str(n) for n in z["physics_names"]]
titles = {"capacity_now": "1. capacity_now (Ah)", "fade_rate": "2. fade_rate (Ah per cycle)",
          "spread": "3. spread (log10 of variance)", "largest_drop": "4. largest_drop (Ah)",
          "spread_growth": "5. spread_growth (per cycle)"}
fig, axes = plt.subplots(5, 1, figsize=(7.2, 10.5), sharex=True)
for ax, j in zip(axes, range(5)):
    ax.plot(t, P[:, j], color=BLUE, lw=1.6)
    ax.set_title(titles[names[j]])
axes[0].axhline(0.88, color=MUTED, lw=1, ls="--")
axes[0].annotate("end of life, 0.88 Ah", (t[0], 0.88), xytext=(0, 4), textcoords="offset points", color=INK2, fontsize=9)
axes[-1].set_xlabel("Cycle t (first prediction at cycle 60)")
fig.suptitle(f"{CELL}: the five physics numbers at every prediction point", x=0.02, ha="left", fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(os.path.join(FIG, "b1c6_c_physics_numbers.png")); plt.close(fig)
print("wrote", sorted(os.listdir(FIG)))
print("b1c6 physics at t=60, 300, last:", [np.round(P[np.searchsorted(t, x)], 5).tolist() for x in (60, 300, t[-1])])
