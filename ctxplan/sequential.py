"""Sequential projective measurements, with optional post-selection.

Each measurement is a list of projectors that sum to the identity. The state
is updated by the Lueders rule after each measurement. If a final projector is
given, only runs that pass it are kept, and the outcome probabilities are
renormalised over those runs (the Aharonov-Bergmann-Lebowitz rule).
"""

from __future__ import annotations

import itertools

import numpy as np


def context_distribution(rho, measurements, final=None):
    """Return (joint, kept).

    joint has one axis per measurement and holds outcome probabilities.
    kept is the fraction of runs that pass the final projector (1.0 if none).
    """
    shape = tuple(len(m) for m in measurements)
    joint = np.zeros(shape)
    for outcome in itertools.product(*(range(s) for s in shape)):
        state = rho
        for m, k in zip(measurements, outcome):
            state = m[k] @ state @ m[k].conj().T
        if final is not None:
            weight = np.trace(final @ state).real
        else:
            weight = np.trace(state).real
        joint[outcome] = max(weight, 0.0)
    kept = float(joint.sum())
    if kept <= 0:
        raise ValueError("post-selection never succeeds for this state")
    return joint / kept, kept
