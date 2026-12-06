"""Peak RAM of a fresh process that loads the whole compact file."""
import os, resource, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
from projecte.curves import load_compact  # noqa: E402
t0 = time.time()
c = load_compact()
print(f"loaded in {time.time() - t0:.2f} s; arrays {sum(v.nbytes for v in c.values()) / 1e6:.1f} MB; "
      f"peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB (python + numpy alone: {base:.0f} MB)")
print({k: (v.shape, str(v.dtype)) for k, v in c.items()})
