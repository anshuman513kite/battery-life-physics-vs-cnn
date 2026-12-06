"""Validity of one cycle (Ansh's decisions D2, D3, D5; 11 Nov 2026).

Every check looks at ONE cycle alone: its 1,000-point curve q[0..999]
(discharge capacity at the voltage marks 3.6 V ... 2.0 V) and its capacity
value (the tester's full discharge capacity). No neighbouring cycle and no
future cycle is used, and no cell or cycle is named anywhere.

  Check R (range):    every value satisfies  -0.05 <= q[i] <= 1.2  (Ah)
  Check B (backward): backward(q) <= 0.02 Ah, where
        backward(q) = sum over i = 0..998 of max(0, q[i] - q[i+1])
      0.02 is a judgement (D3): the audit found no natural gap.
  Check E (end gap):  0 <= capacity - q[999] <= 0.2 Ah  (D5)
      The total delivered cannot be less than what had been delivered by
      2.0 V; and among cycles passing R and B the largest gap was 0.137 Ah.

A cycle is valid only if it passes R, B and E.

Cell-level exclusions (D4) are decisions, not rules; they live in one data
file, config/v0_1_excluded_cells.json, with their reasons.
"""
import json
import os

import numpy as np

R_LO, R_HI = -0.05, 1.2
B_TOL = 0.02          # D3
B_TOL_SENSITIVITY = 0.005   # D3: evaluation-time re-scoring only
E_LO, E_HI = 0.0, 0.2  # D5

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDED_CELLS_FILE = os.path.join(ROOT, "config", "v0_1_excluded_cells.json")


def backward(q):
    """Total backward movement of each curve along the ruler (Ah). q: (..., 1000)."""
    q = np.asarray(q, dtype=np.float64)
    return np.clip(q[..., :-1] - q[..., 1:], 0, None).sum(axis=-1)


def fails_R(q):
    q = np.asarray(q, dtype=np.float64)
    return (q < R_LO).any(axis=-1) | (q > R_HI).any(axis=-1)


def fails_B(q, tol=B_TOL):
    return backward(q) > tol


def end_gap(q, capacity):
    """capacity value minus the last value of the curve (Ah)."""
    return np.asarray(capacity, dtype=np.float64) - np.asarray(q, dtype=np.float64)[..., -1]


def fails_E(q, capacity):
    g = end_gap(q, capacity)
    return (g < E_LO) | (g > E_HI)


def cycle_checks(q, capacity, tol=B_TOL):
    """Dict of boolean arrays: fail_R, fail_B, fail_E, valid."""
    r, b, e = fails_R(q), fails_B(q, tol), fails_E(q, capacity)
    return {"fail_R": r, "fail_B": b, "fail_E": e, "valid": ~(r | b | e)}


def excluded_cells(path=EXCLUDED_CELLS_FILE):
    """Set of cell ids excluded from v0.1 by Ansh's recorded decisions (D4)."""
    with open(path) as fh:
        return set(json.load(fh)["excluded"])
