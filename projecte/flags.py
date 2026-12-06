"""Evaluation-only flags that need a rule (Step 5A-2, 13 Nov 2026).

These flags are NEVER model inputs and NEVER validity checks (decision D7).
They exist only to re-score finished models on subsets of the test windows.

Label dip (Desk 2 D1; the Step 4C Q2 rule, unchanged):
    a cell's label sits on a one-cycle dip if its label cycle lies inside the
    record and the capacity at the label cycle is more than DIP_TOL Ah below
    the median of the DIP_BEFORE cycles before it.
    A label beyond the record has no measured capacity, so it is never a dip.
The rule looks at the label, i.e. at the end of the cell's life, which is
why it can only be an evaluation flag. No cell is named here.
"""
import numpy as np

DIP_TOL = 0.005    # Ah, as in Step 4C Q2
DIP_BEFORE = 4     # cycles before the label cycle, as in Step 4C Q2


def label_on_dip(capacity, label, n_record):
    """capacity: the cell's kept capacity per cycle (cycle 1 at index 0);
    label: the label cycle; n_record: the number of cycles in the cell's record."""
    label = int(label)
    if label > int(n_record):
        return False                      # label beyond the record: nothing measured
    if label - 1 < DIP_BEFORE or label > len(capacity):
        raise ValueError("label cycle has too few cycles before it, or is not in the compact data")
    cap = np.asarray(capacity, dtype=np.float64)
    before = np.median(cap[label - 1 - DIP_BEFORE: label - 1])
    return bool(cap[label - 1] - before < -DIP_TOL)
