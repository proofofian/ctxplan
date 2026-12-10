"""How many events an experiment needs, and a Monte Carlo check.

Each context j yields products a*b in {+1, -1}. With N_j events in context j,
the estimate of E_j has variance (1 - E_j^2) / N_j, and the witness estimate
S = sum_j E_j has variance sum_j (1 - E_j^2) / N_j.
"""

from __future__ import annotations

import math

import numpy as np


def sigma(E, events_per_context) -> float:
    E = np.asarray(E, dtype=float)
    N = np.broadcast_to(np.asarray(events_per_context, dtype=float), E.shape)
    return float(math.sqrt(((1 - E**2) / N).sum()))


def allocation(E, total_events: float, scheme: str = "equal") -> np.ndarray:
    """Split total events across contexts.

    "equal" gives each context the same share. "optimal" gives each context a
    share proportional to its standard deviation, which minimises the
    variance of S for a fixed total (Neyman allocation).
    """
    E = np.asarray(E, dtype=float)
    if scheme == "equal":
        w = np.ones_like(E)
    elif scheme == "optimal":
        w = np.sqrt(np.clip(1 - E**2, 1e-15, None))
    else:
        raise ValueError(f"unknown allocation scheme {scheme!r}")
    return total_events * w / w.sum()


def events_needed(E, reference: float, k_sigma: float = 5.0, scheme: str = "equal",
                  side: str = "below", paired: bool = False) -> float:
    """Smallest total number of events that puts S k_sigma standard
    deviations away from a reference value.

    side="below": S must sit below the reference (testing the noncontextual
    bound). side="either": any departure counts (testing a predicted
    deviation from the quantum value). paired=True doubles the variance, for
    when the reference is itself measured with the same number of events
    (for example a long-delay control bin) instead of taken from theory.
    Returns inf if there is no gap to detect.
    """
    E = np.asarray(E, dtype=float)
    gap = reference - E.sum()
    if side == "either":
        gap = abs(gap)
    elif side != "below":
        raise ValueError("side must be 'below' or 'either'")
    if gap <= 1e-15:
        return math.inf
    v = 1 - E**2
    if scheme == "equal":
        # Var = n * sum(v) / T
        coeff = len(E) * v.sum()
    elif scheme == "optimal":
        coeff = np.sqrt(v).sum() ** 2
    else:
        raise ValueError(f"unknown allocation scheme {scheme!r}")
    if paired:
        coeff *= 2
    return float(k_sigma**2 * coeff / gap**2)


def monte_carlo(E, events_per_context, trials: int = 2000, seed: int = 0) -> np.ndarray:
    """Simulate the experiment many times and return the estimated S of each."""
    rng = np.random.default_rng(seed)
    E = np.asarray(E, dtype=float)
    N = np.broadcast_to(np.asarray(events_per_context), E.shape).astype(int)
    p_plus = (1 + E) / 2
    plus = rng.binomial(N, p_plus, size=(trials, len(E)))
    est = (2 * plus - N) / N
    return est.sum(axis=1)
