"""From source rate to run time.

A detected event needs the source to fire, every detector in the context to
click, and (if used) post-selection to pass. So the useful event rate is

    rate = source_rate * product(efficiencies) * duty_cycle * kept

where kept is the post-selection success fraction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Setup:
    source_rate_hz: float
    efficiencies: list[float] = field(default_factory=lambda: [1.0])
    duty_cycle: float = 1.0
    overhead_per_context_s: float = 0.0

    def __post_init__(self):
        if self.source_rate_hz <= 0:
            raise ValueError("source rate must be positive")
        for e in [*self.efficiencies, self.duty_cycle]:
            if not 0.0 < e <= 1.0:
                raise ValueError("efficiencies and duty cycle must be in (0, 1]")

    def event_rate(self, kept: float = 1.0) -> float:
        return self.source_rate_hz * math.prod(self.efficiencies) * self.duty_cycle * kept


def runtime_s(events_per_context, rates_per_context, setup: Setup) -> float:
    """Total time: counting time in every context, plus a fixed overhead per
    context for switching and alignment."""
    total = 0.0
    for n, r in zip(events_per_context, rates_per_context):
        total += math.inf if r <= 0 else n / r
        total += setup.overhead_per_context_s
    return total


def implied_rate_hz(events: float, seconds: float) -> float:
    """The event rate a stated (events, time) pair requires."""
    return events / seconds


def format_duration(s: float) -> str:
    if math.isinf(s):
        return "never"
    if s < 120:
        return f"{s:.1f} s"
    if s < 7200:
        return f"{s / 60:.1f} min"
    if s < 172800:
        return f"{s / 3600:.1f} h"
    if s < 3.156e7:
        return f"{s / 86400:.1f} days"
    return f"{s / 3.156e7:.2g} years"
