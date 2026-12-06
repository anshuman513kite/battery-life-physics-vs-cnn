"""The exam splits on the development cells. All are deterministic given the seed.

- easy:        random 80/20 over windows (cells are shared on purpose).
- honest:      5 folds by whole cell; each fold gets a similar share of batch 1
               and batch 2 cells.
- cross-batch: train on batch 1 / test on batch 2, and the reverse.
The hardest exam (batch 3) is not built here.
"""
import numpy as np

SEEDS = (0, 1, 2, 3, 4)
N_FOLDS = 5


def easy_split(n_windows, seed, test_share=0.2):
    """Sorted window numbers of the test side; the rest are training."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_windows)
    n_test = int(round(test_share * n_windows))
    return np.sort(perm[:n_test]).astype(np.int32)


def honest_folds(cell_ids, batches, seed):
    """Five lists of cell ids. Batch 1 cells are dealt round-robin from fold 0,
    batch 2 cells from fold 1, so fold sizes come out 17, 17, 17, 17, 16."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(N_FOLDS)]
    for b, first in ((1, 0), (2, 1)):
        cells = np.array([c for c, bb in zip(cell_ids, batches) if bb == b])
        cells = cells[rng.permutation(len(cells))]
        for i, c in enumerate(cells):
            folds[(first + i) % N_FOLDS].append(str(c))
    return [sorted(f) for f in folds]


def cross_batch(cell_ids, batches):
    b1 = sorted(str(c) for c, b in zip(cell_ids, batches) if b == 1)
    b2 = sorted(str(c) for c, b in zip(cell_ids, batches) if b == 2)
    return {"train_b1_test_b2": {"train": b1, "test": b2},
            "train_b2_test_b1": {"train": b2, "test": b1}}
