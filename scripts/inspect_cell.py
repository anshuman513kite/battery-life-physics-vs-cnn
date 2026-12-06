"""Print the structure of ONE processed cell file (BatteryLife .pkl).

Safety: pickle can run code when loaded. This loader only allows the two
numpy types that a pickletools scan found in the file; anything else raises.
Refuses batch 3 and batch 4 files (both sealed).

Usage: python -I scripts/inspect_cell.py data/MATR/MATR_b1c6.pkl
"""
import pickle
import re
import resource
import sys

import numpy as np

ALLOWED = {
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "dtype"),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        if module.startswith("numpy") and name == "scalar":
            from numpy._core.multiarray import scalar
            return scalar
        return np.dtype


def describe(x, indent="", max_items=8):
    pad = indent
    if isinstance(x, dict):
        print(f"{pad}dict with {len(x)} keys")
        for k, v in x.items():
            print(f"{pad}  [{k!r}]:", end=" ")
            if isinstance(v, (dict, list)):
                print()
                describe(v, indent + "    ", max_items)
            else:
                print(short(v))
    elif isinstance(x, list):
        types = {type(e).__name__ for e in x}
        print(f"{pad}list len={len(x)} element types={types}")
        if x and all(isinstance(e, (dict, list)) for e in x):
            print(f"{pad}  element [0]:")
            describe(x[0], indent + "    ", max_items)
        elif x:
            print(f"{pad}  first {min(len(x), max_items)}: {x[:max_items]}")
    else:
        print(f"{pad}{short(x)}")


def short(v):
    if isinstance(v, (list, tuple)):
        return f"{type(v).__name__} len={len(v)} first={list(v[:5])}"
    if isinstance(v, np.ndarray):
        return f"ndarray shape={v.shape} dtype={v.dtype}"
    s = repr(v)
    return f"{type(v).__name__}: {s[:200]}"


def main(path):
    if re.search(r"_b[34]c\d+\.pkl$", path):
        sys.exit("Refusing: batches 3 and 4 are sealed.")
    with open(path, "rb") as f:
        obj = SafeUnpickler(f).load()
    describe(obj)
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"\nPEAK_RSS_MB {peak_kb / 1024:.1f}")
    return obj


if __name__ == "__main__":
    main(sys.argv[1])
