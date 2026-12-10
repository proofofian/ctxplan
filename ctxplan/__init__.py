"""ctxplan: plan contextuality experiments before building them."""

from .noise import dephase, depolarize
from .plan import BinResult, crossover, plan_bin, postselection_baseline, sweep
from .rates import Setup
from .witness import CycleWitness

__all__ = ["CycleWitness", "Setup", "BinResult", "plan_bin", "sweep", "crossover",
           "postselection_baseline", "depolarize", "dephase"]
__version__ = "0.1.0"
