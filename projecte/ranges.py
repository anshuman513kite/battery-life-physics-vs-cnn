"""Fixed bounds for the Step 4C range audit (a test guard, NOT a validity check).

Set on 11 Nov 2026 after seeing the Step 4B A8 ranges, so they are a
judgement; each is wide enough for every value seen after the rule, and narrow
enough that the corrupted values of Step 4 (largest_drop -1,186 Ah, spread +4.1,
fade_rate +0.0013) would fail. A value outside them stops the tests; nothing is
removed because of them. The same bounds apply to both batches.
"""
RANGE_BOUNDS = {
    "capacity": (0.85, 1.15),          # Ah; nominal 1.1, end of life near 0.88
    "capacity_now": (0.85, 1.15),      # Ah; same quantity at the window's last cycle
    "fade_rate": (-0.005, 0.001),      # Ah per cycle; -0.005 over 45 cycles = -0.225 Ah
    "spread": (-8.0, -1.0),            # log10(Ah^2); -1 = a curve 0.32 Ah away from its reference
    "largest_drop": (-0.6, 0.01),      # Ah
    "spread_growth": (-0.02, 0.06),    # log10 units per cycle
}
