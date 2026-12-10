"""Starting points taken from published KCBS experiments.

Each preset records the witness value the experiment reported and, where the
paper gives one, its event rate. ctxplan turns the reported value into the
depolarizing noise strength that reproduces it, so a plan starts from what a
real setup achieved instead of from the ideal value. That noise strength is a
summary of all the experiment's imperfections, not a measured physical noise.
A rate of None means the paper does not state one: supply your own with --rate.
"""

from __future__ import annotations

from dataclasses import dataclass

from .noise import depolarize
from .plan import crossover
from .witness import CycleWitness


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    platform: str
    reported_S: float
    reported_sigma: float
    rate_hz: float | None
    citation: str
    note: str


PRESETS = {
    p.key: p
    for p in [
        Preset(
            key="lapkiewicz2011",
            label="Photonic KCBS, Lapkiewicz et al. 2011",
            platform="heralded single photons, cascaded interferometers",
            reported_S=-3.893,
            reported_sigma=0.006,
            rate_hz=3500.0,
            citation="R. Lapkiewicz et al., Nature 474, 490-493 (2011), doi:10.1038/nature10119",
            note="About 3,500 heralded photons per second (Methods).",
        ),
        Preset(
            key="malinowski2018",
            label="Trapped-ion KCBS, Malinowski et al. 2018",
            platform="single 40Ca+ ion, cryogenic surface trap",
            reported_S=-3.926,
            reported_sigma=0.014,
            rate_hz=None,
            citation="M. Malinowski et al., Phys. Rev. A 98, 050102 (2018), arXiv:1712.06494",
            note="10,000 repetitions per correlator; the paper gives no shot rate.",
        ),
    ]
}


def equivalent_noise(S: float, n: int = 5, tol: float = 1e-12) -> float:
    """Depolarizing strength at which the ideal state gives witness value S."""
    w = CycleWitness(n)
    if S < w.quantum_bound - 1e-9:
        raise ValueError("S is below the quantum value; no noise strength reproduces it")
    lo, hi = 0.0, crossover(w)
    if S >= w.nc_bound:
        raise ValueError("S does not violate the noncontextual bound")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if w.value(depolarize(w.ideal_state(), mid)) < S:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
