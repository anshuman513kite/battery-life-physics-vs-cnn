"""Safe, sealed-batch-aware loading of the BatteryLife MATR files.

- Pickles can run code when loaded, so only the two numpy types the files
  need are allowed.
- Batches 3 and 4 are sealed: any path or label key outside b1/b2 is refused
  or dropped before anything else happens.
"""
import json
import os
import pickle
import re
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "MATR")
LABELS_ZIP = os.path.join(ROOT, "data", "zenodo_labels", "Life labels.zip")
COMPACT = os.path.join(ROOT, "data", "compact", "dev_compact.npz")
WINDOWS = os.path.join(ROOT, "data", "compact", "dev_windows.npz")

DEV_RE = re.compile(r"^MATR_b([12])c(\d+)(\.pkl)?$")
NOMINAL_AH = 1.1
N_MARKS = 1000
V_GRID = np.linspace(3.6, 2.0, N_MARKS)  # verified against raw readings in Step 3

_ALLOWED = {
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "dtype"),
}


class SealedBatchError(Exception):
    """Raised when something tries to open a batch 3 or batch 4 cell."""


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        if name == "scalar":
            from numpy._core.multiarray import scalar
            return scalar
        return np.dtype


def check_dev_path(path):
    """Raise SealedBatchError unless the file name is a batch 1 or 2 cell."""
    name = os.path.basename(path)
    if not DEV_RE.match(name):
        raise SealedBatchError(f"{name}: only batch 1 and 2 cells may be opened")
    return name


def load_cell(path):
    """Load one raw development cell. The name is checked before the file is opened."""
    check_dev_path(path)
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


def dev_cell_files():
    """Batch 1 and 2 file names, sorted by batch and then by cell number."""
    files = [f for f in os.listdir(RAW_DIR) if DEV_RE.match(f)]
    return sorted(files, key=lambda f: tuple(int(x) for x in DEV_RE.match(f).groups()[:2]))


def dev_labels():
    """{cell id: labelled cycle life} for b1/b2 only; other rows are dropped at once."""
    raw = json.loads(zipfile.ZipFile(LABELS_ZIP).read("Life labels/MATR_labels.json"))
    kept = {k[:-4]: int(v) for k, v in raw.items() if DEV_RE.match(k)}
    del raw
    return kept
