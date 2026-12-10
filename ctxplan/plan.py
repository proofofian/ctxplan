"""Plan a sweep: for each noise setting ("bin"), what S to expect, how many
events are needed, and how long the bin takes to run."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import stats
from .noise import CHANNELS
from .rates import Setup, runtime_s
from .witness import CycleWitness


@dataclass
class BinResult:
    noise: float
    S: float
    kept: float  # mean post-selection success fraction across contexts
    events: float  # total events counted in the bin
    sigma: float  # standard deviation of the S estimate
    k_sigma: float  # how many sigma S sits below the noncontextual bound
    runtime_s: float


def plan_bin(
    witness: CycleWitness,
    setup: Setup,
    noise: float,
    channel: str = "depolarizing",
    final: np.ndarray | None = None,
    k_sigma: float | None = 5.0,
    events: float | None = None,
    scheme: str = "equal",
) -> BinResult:
    """Give either k_sigma (solve for events) or events (solve for k_sigma)."""
    if (k_sigma is None) == (events is None):
        raise ValueError("give exactly one of k_sigma or events")
    rho = CHANNELS[channel](witness.ideal_state(), noise)
    E, q = witness.correlators(rho, final)
    S = float(E.sum())
    gap = witness.nc_bound - S
    if events is None:
        events = stats.events_needed(E, witness.nc_bound, k_sigma, scheme)
    if math.isinf(events):
        return BinResult(noise, S, float(q.mean()), math.inf, math.nan, 0.0, math.inf)
    per_ctx = stats.allocation(E, events, scheme)
    sig = stats.sigma(E, per_ctx)
    rates = [setup.event_rate(qj) for qj in q]
    k = gap / sig if gap > 0 else 0.0
    return BinResult(noise, S, float(q.mean()), events, sig, k, runtime_s(per_ctx, rates, setup))


def sweep(witness, setup, noises, **kw) -> list[BinResult]:
    return [plan_bin(witness, setup, lam, **kw) for lam in noises]


def postselection_baseline(witness: CycleWitness, final: np.ndarray) -> float:
    """S produced by post-selection alone.

    The input is the maximally mixed state, which carries no contextuality.
    If this value is below the noncontextual bound, a violation seen in
    post-selected data cannot by itself show contextuality: the selection
    can manufacture it.
    """
    mixed = np.eye(3) / 3
    return witness.value(mixed, final)


def crossover(witness: CycleWitness, channel: str = "depolarizing", final=None, tol=1e-10) -> float:
    """Noise strength at which S reaches the noncontextual bound (bisection).
    Returns nan if the ideal state does not violate the bound."""

    def f(lam):
        rho = CHANNELS[channel](witness.ideal_state(), lam)
        return witness.value(rho, final) - witness.nc_bound

    lo, hi = 0.0, 1.0
    if f(lo) >= 0:
        return math.nan
    if f(hi) < 0:
        return 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
