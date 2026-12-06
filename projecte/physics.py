"""The five physics numbers (STUDY_GUIDE, Step 2 addendum; exact definitions in Step 4).

1. capacity_now  = full discharge capacity at cycle t (Ah)
2. fade_rate     = slope of a least-squares line through the 10 capacity values
                   against cycle number (Ah per cycle)
3. spread        = log10 of the variance of the difference curve at cycle t
                   across the 1,000 marks
4. largest_drop  = minimum of the difference curve at cycle t (Ah)
5. spread_growth = slope of a least-squares line through the 10 spread values
                   against cycle number

A variance of zero has no logarithm. That case raises an error; it is never
patched silently.
"""
import numpy as np

PHYSICS_NAMES = ("capacity_now", "fade_rate", "spread", "largest_drop", "spread_growth")


class UndefinedSpread(ValueError):
    """The difference curve has zero (or non-finite) variance, so log10 is undefined."""


def curve_variance(diff):
    """Variance across the marks (average squared distance from the mean)."""
    return np.var(np.asarray(diff, dtype=np.float64), axis=-1)


def spread_log10(variance):
    """log10 of the variance. Raises UndefinedSpread if any variance is not > 0."""
    v = np.asarray(variance, dtype=np.float64)
    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise UndefinedSpread("variance is zero or not finite; log10 is undefined")
    return np.log10(v)


def largest_drop(diff):
    """Most negative point of the difference curve (Ah)."""
    return np.min(np.asarray(diff, dtype=np.float64), axis=-1)


def ls_slope(x, y):
    """Slope of the least-squares straight line of y against x (along the last axis)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xc = x - x.mean(axis=-1, keepdims=True)
    yc = y - y.mean(axis=-1, keepdims=True)
    return (xc * yc).sum(axis=-1) / (xc * xc).sum(axis=-1)
