"""Command line: python -m ctxplan <command> ...

  plan   sweep noise settings and print S, events and run time per bin
  check  test a stated (events, time) claim against a source setup
  plot   draw S and run time against noise (needs matplotlib)
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from . import stats
from .ansatz import erfc_curve, symmetric_correlators
from .plan import crossover, postselection_baseline, sweep
from .presets import PRESETS, equivalent_noise
from .rates import Setup, format_duration, implied_rate_hz
from .witness import CycleWitness


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _noises(text: str) -> list[float]:
    if ":" in text:
        start, stop, count = text.split(":")
        return list(np.linspace(float(start), float(stop), int(count)))
    return _floats(text)


def _final(text: str | None):
    if not text:
        return None
    v = np.array(_floats(text), dtype=float)
    if v.shape != (3,) or not np.linalg.norm(v):
        raise SystemExit("--final needs three numbers, for example 1,0,0")
    v = v / np.linalg.norm(v)
    return np.outer(v, v)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--n", type=int, default=5, help="cycle length, odd, at least 5 (default 5, KCBS)")
    p.add_argument("--channel", choices=["depolarizing", "dephasing"], default="depolarizing")
    p.add_argument("--final", help="post-select on this qutrit state, e.g. 1,0,0")
    p.add_argument("--rate", type=float, default=100e3, help="source rate in Hz (default 100000)")
    p.add_argument("--eff", type=_floats, default=[1.0], help="detector efficiencies, comma separated")
    p.add_argument("--duty", type=float, default=1.0, help="duty cycle (default 1)")
    p.add_argument("--overhead", type=float, default=0.0, help="seconds of overhead per context")
    p.add_argument("--alloc", choices=["equal", "optimal"], default="equal")


def _setup(a) -> Setup:
    return Setup(a.rate, a.eff, a.duty, a.overhead)


def _apply_preset(a) -> None:
    if not getattr(a, "preset", None):
        return
    p = PRESETS[a.preset]
    if a.n != 5:
        raise SystemExit("presets are KCBS experiments; use --n 5")
    lam = equivalent_noise(p.reported_S)
    a.noise = repr(lam)
    if p.rate_hz is not None and not a.rate_given:
        a.rate = p.rate_hz
    print(f"Preset: {p.label}")
    print(f"  reported S = {p.reported_S} ({p.reported_sigma}); {p.citation}")
    print(f"  reproduced here by depolarizing noise {lam:.4f}")
    if p.rate_hz is None and not a.rate_given:
        print(f"  {p.note} Using --rate {a.rate:g}; pass your own.")
    else:
        print(f"  {p.note}")
    print()


def cmd_presets(a) -> int:
    for p in PRESETS.values():
        rate = "rate not published" if p.rate_hz is None else f"{p.rate_hz:g} Hz"
        print(f"{p.key:16} {p.label}")
        print(f"{'':16} S = {p.reported_S} ({p.reported_sigma}), {rate}; noise {equivalent_noise(p.reported_S):.4f}")
        print(f"{'':16} {p.citation}")
    return 0


def cmd_plan(a) -> int:
    _apply_preset(a)
    w = CycleWitness(a.n)
    kw = dict(channel=a.channel, final=_final(a.final), scheme=a.alloc)
    if a.events:
        kw.update(events=a.events, k_sigma=None)
    else:
        kw.update(k_sigma=a.sigma)
    rows = sweep(w, _setup(a), _noises(a.noise), **kw)
    if a.json:
        print(json.dumps([r.__dict__ for r in rows], indent=2, default=float))
        return 0
    print(f"{a.n}-cycle witness: noncontextual bound {w.nc_bound:g}, quantum bound {w.quantum_bound:.4f}")
    lam_c = crossover(w, a.channel, kw["final"])
    if not math.isnan(lam_c):
        print(f"S reaches the noncontextual bound at {a.channel} noise {lam_c:.4f}")
    if kw["final"] is not None:
        base = postselection_baseline(w, kw["final"])
        print(f"Post-selection alone, on a state with no contextuality, gives S = {base:.4f}")
        if base < w.nc_bound:
            print("WARNING: post-selection by itself violates the bound here, so a violation in")
            print("post-selected data is not evidence of contextuality without further argument.")
    print()
    print(f"{'noise':>7} {'S':>8} {'kept':>6} {'events':>11} {'sigma':>8} {'k':>6} {'run time':>10}")
    for r in rows:
        ev = "-" if math.isinf(r.events) else f"{r.events:.3g}"
        sg = "-" if math.isnan(r.sigma) else f"{r.sigma:.4f}"
        print(f"{r.noise:7.3f} {r.S:8.4f} {r.kept:6.3f} {ev:>11} {sg:>8} {r.k_sigma:6.1f} "
              f"{format_duration(r.runtime_s):>10}")
    return 0


def cmd_check(a) -> int:
    setup = _setup(a)
    needed = implied_rate_hz(a.events, a.seconds)
    available = setup.event_rate(a.kept)
    print(f"Claim: {a.events:.3g} events in {format_duration(a.seconds)}")
    print(f"  needs an event rate of {needed:.4g} Hz")
    print(f"  the setup gives {available:.4g} Hz "
          f"(source {setup.source_rate_hz:.4g} Hz x efficiencies x duty x kept {a.kept:g})")
    actual = a.events / available
    print(f"  so the counting actually takes {format_duration(actual)}")
    ratio = available / needed
    if 0.8 <= ratio <= 1.25:
        print("  consistent (within 25%)")
        return 0
    print(f"  inconsistent: the setup is {ratio:.3g} times {'faster' if ratio > 1 else 'slower'} than the claim")
    return 1


def cmd_deviation(a) -> int:
    w = CycleWitness(a.n)
    setup = _setup(a)
    rate = setup.event_rate(a.kept)
    print(f"erfc ansatz: S runs from {w.nc_bound:g} (small K) to {w.quantum_bound:.4f} (large K), "
          f"centre {a.dbar:g}, width {a.width:g}")
    ref = "a measured control bin" if a.paired else "the theoretical quantum value"
    print(f"Detecting departure from {ref}; event rate {rate:.4g} Hz\n")
    head = "events for k" if not a.events else "k at fixed events"
    print(f"{'K':>7} {'S(K)':>8} {'deviation':>10} {head:>18} {'run time':>10}")
    total = 0.0
    for K in _noises(a.K):
        S = erfc_curve(K, a.dbar, a.width, w.quantum_bound, w.nc_bound)
        E = symmetric_correlators(S, a.n)
        dev = S - w.quantum_bound
        if a.events:
            ev = a.events
            sig = stats.sigma(E, stats.allocation(E, ev, a.alloc))
            if a.paired:
                sig *= math.sqrt(2)
            col = f"{abs(dev) / sig:.1f} sigma"
        else:
            ev = stats.events_needed(E, w.quantum_bound, a.sigma, a.alloc, side="either", paired=a.paired)
            col = "-" if math.isinf(ev) else f"{ev:.3g}"
        t = ev / rate + a.overhead * a.n if not math.isinf(ev) else math.inf
        total += t
        print(f"{K:7.3f} {S:8.4f} {dev:10.2e} {col:>18} {format_duration(t):>10}")
    print(f"\ntotal run time: {format_duration(total)}")
    return 0


def cmd_plot(a) -> int:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("plot needs matplotlib: pip install matplotlib", file=sys.stderr)
        return 2
    w = CycleWitness(a.n)
    noises = _noises(a.noise)
    rows = sweep(w, _setup(a), noises, channel=a.channel, final=_final(a.final),
                 k_sigma=a.sigma, scheme=a.alloc)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    ax1.plot(noises, [r.S for r in rows], color="black")
    ax1.axhline(w.nc_bound, ls="--", color="gray", label=f"noncontextual bound {w.nc_bound:g}")
    ax1.axhline(w.quantum_bound, ls=":", color="gray", label=f"quantum bound {w.quantum_bound:.3f}")
    ax1.set_ylabel("S")
    ax1.legend(fontsize=8)
    t = [r.runtime_s if not math.isinf(r.runtime_s) else np.nan for r in rows]
    ax2.semilogy(noises, t, color="black")
    ax2.set_ylabel(f"run time to {a.sigma:g} sigma (s)")
    ax2.set_xlabel(f"{a.channel} noise strength")
    fig.tight_layout()
    fig.savefig(a.out)
    print(f"wrote {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ctxplan", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="S, events and run time per noise bin")
    _common(p)
    p.add_argument("--noise", default="0:0.2:5", help="list a,b,c or range start:stop:count")
    p.add_argument("--sigma", type=float, default=5.0, help="target separation in sigma (default 5)")
    p.add_argument("--events", type=float, help="fix events per bin instead of a sigma target")
    p.add_argument("--json", action="store_true")
    p.add_argument("--preset", choices=sorted(PRESETS), help="start from a published experiment (see: ctxplan presets)")
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("presets", help="list published experiments to start from")
    p.set_defaults(fn=cmd_presets)

    p = sub.add_parser("check", help="test a stated events-and-time claim")
    _common(p)
    p.add_argument("--events", type=float, required=True)
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--kept", type=float, default=1.0, help="post-selection success fraction")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("deviation", help="bins along an erfc deviation curve (eq. 3.8 style)")
    _common(p)
    p.add_argument("--K", default="0:6:10", help="control values, list or start:stop:count")
    p.add_argument("--dbar", type=float, default=2.32, help="curve centre (default log2(5), about 2.32)")
    p.add_argument("--width", type=float, default=1.0, help="curve width (default 1)")
    p.add_argument("--sigma", type=float, default=5.0)
    p.add_argument("--events", type=float, help="fix events per bin instead of a sigma target")
    p.add_argument("--kept", type=float, default=1.0, help="post-selection success fraction")
    p.add_argument("--paired", action="store_true", help="reference is a measured control bin")
    p.set_defaults(fn=cmd_deviation)

    p = sub.add_parser("plot", help="plot S and run time against noise")
    _common(p)
    p.add_argument("--noise", default="0:0.41:83")
    p.add_argument("--sigma", type=float, default=5.0)
    p.add_argument("--out", default="ctxplan.png")
    p.set_defaults(fn=cmd_plot)

    argv = sys.argv[1:] if argv is None else list(argv)
    a = ap.parse_args(argv)
    a.rate_given = any(x == "--rate" or x.startswith("--rate=") for x in argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
