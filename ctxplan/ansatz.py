"""Phenomenological deviation curves.

Some proposals predict that S departs from the quantum value as a control
parameter changes, rather than from noise. This module holds one such curve,
the complementary-error-function ansatz of eq. (3.8) in Staley, "Pruning as
Rendering" (aiXiv 260519.000007, 2026):

    S(K) = S_QM + (S_NC - S_QM) * 1/2 * erfc((K - dbar) / (sqrt(2) * width))

S runs from the noncontextual value S_NC at small K to the quantum value S_QM
at large K, centred at K = dbar. The paper presents this form as an
illustrative ansatz, and so does this module: it is a planning input, not a
prediction.
"""

from __future__ import annotations

import math

import numpy as np


def erfc_curve(K: float, dbar: float, width: float, s_qm: float, s_nc: float) -> float:
    if width <= 0:
        raise ValueError("width must be positive")
    return s_qm + (s_nc - s_qm) * 0.5 * math.erfc((K - dbar) / (math.sqrt(2) * width))


def symmetric_correlators(S: float, n: int) -> np.ndarray:
    """Spread S evenly over the n contexts. This assumes every context shifts
    by the same amount, the symmetric case of eq. (3.7) in the same paper."""
    if abs(S) > n:
        raise ValueError("|S| cannot exceed the number of contexts")
    return np.full(n, S / n)
