# ctxplan

Plan a contextuality experiment before you build it.

`ctxplan` answers the questions a proposal has to get right before anyone buys optics: what value of the witness should the experiment see, how many events does each setting need to tell that value apart from the alternative, and how long will that take on a given source and set of detectors. It also checks a stated "N events in T minutes" claim against the rate the setup can actually deliver, and it warns when post-selection by itself could produce the violation the experiment is looking for.

It is a small, pure-Python package (NumPy only; Matplotlib optional for plots), MIT licensed, with no hardware or paid services needed.

## Architecture

Every command goes through `__main__.py`, which parses the options, applies a preset if one is named, and calls the planner modules. `plan.py` handles each noise bin: it applies the noise channel to the ideal state, asks `CycleWitness` for the correlators and the post-selection kept fraction, and uses `stats.py` and `rates.py` to turn those into events and run time. `check` uses only the rate model, and `deviation` builds its bins from the erfc curve in `ansatz.py`.

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        OPTS["Setup options<br/>--n, --noise, --channel, --final,<br/>--rate, --eff, --duty, --overhead, --alloc"]
        SEL["--preset name"]
        CLAIM["Claim to check<br/>--events, --seconds, --kept"]
        CURVE["Deviation curve<br/>--K, --dbar, --width, --paired"]
    end

    CLI["__main__.py<br/>ctxplan plan, check, deviation,<br/>plot, presets"]

    subgraph MODS["Planner modules"]
        PRE["presets.py<br/>PRESETS, equivalent_noise"]
        PLAN["plan.py<br/>sweep, plan_bin, crossover,<br/>postselection_baseline"]
        NOISE["noise.py<br/>depolarize, dephase"]
        WIT["witness.py<br/>CycleWitness: bounds, ideal state,<br/>correlators and kept fraction"]
        SEQ["sequential.py<br/>context_distribution:<br/>Lueders rule, ABL post-selection"]
        STATS["stats.py<br/>sigma, allocation, events_needed"]
        RATES["rates.py<br/>Setup.event_rate, runtime_s,<br/>implied_rate_hz"]
        ANS["ansatz.py<br/>erfc_curve, symmetric_correlators"]
    end

    subgraph OUT["Outputs"]
        TABLE["Per-bin table: S, kept, events,<br/>sigma, k, run time, or --json"]
        WARN["Post-selection warning"]
        VERDICT["check: consistent or not<br/>exit code 0 or 1"]
        PNG["plot: PNG of S and run time"]
    end

    OPTS --> CLI
    SEL --> CLI
    CLAIM --> CLI
    CURVE --> CLI
    CLI -- "--preset" --> PRE
    PRE -- "crossover" --> PLAN
    CLI -- "plan, plot" --> PLAN
    PLAN --> NOISE
    PLAN --> WIT
    WIT --> SEQ
    PLAN --> STATS
    PLAN --> RATES
    CLI -- "check" --> RATES
    CLI -- "deviation" --> ANS
    CLI -- "deviation" --> STATS
    CLI --> TABLE
    CLI --> WARN
    CLI --> VERDICT
    CLI --> PNG
```

## What it models

The witness is the odd n-cycle noncontextuality inequality. KCBS (Klyachko, Can, Binicioglu and Shumovsky, 2008) is the n = 5 case:

| | n = 5 (KCBS) | general odd n |
|---|---|---|
| Witness | S = sum of the five neighbour correlators | S = sum of n neighbour correlators |
| Noncontextual bound | S >= -3 | S >= -(n - 2) |
| Quantum value on a qutrit | 5 - 4 sqrt(5), about -3.944 | -n (3 cos(pi/n) - 1) / (1 + cos(pi/n)) |

Each observable is A_j = 2 P_j - I for a qutrit projector P_j, with neighbouring vectors orthogonal so each pair can be measured together. On top of that, the package provides:

- **Noise channels:** depolarizing and dephasing, with a strength between 0 and 1. Dephasing defaults to the Fourier basis. In the standard basis it would leave the ideal KCBS state untouched and hide the effect.
- **Sequential measurement with post-selection:** contexts are measured one after the other using the Lueders rule. An optional final state keeps only the runs that pass it (the Aharonov-Bergmann-Lebowitz rule), and the fraction kept feeds into the event rate.
- **Statistics:** each context gives products in {+1, -1}, so with N_j events context j contributes variance (1 - E_j^2) / N_j. Events can be split equally across contexts or in proportion to each context's standard deviation, which minimises the total for a target significance. A Monte Carlo check confirms the analytic error bars.
- **Rates:** useful event rate = source rate x detector efficiencies x duty cycle x post-selection kept fraction, plus a fixed overhead per context for switching and alignment.
- **Deviation curves:** some proposals predict that S moves away from the quantum value as a control parameter changes. `ctxplan` includes the complementary-error-function curve used in one such proposal (see the example below) and plans bins along it.

## Install and run

```
pip install numpy matplotlib
python -m ctxplan plan
python -m unittest discover -s tests -t .
```

Commands:

| Command | What it does |
|---|---|
| `plan` | For each noise setting, give S, events needed for a target significance (or the significance reached at fixed events), and the run time |
| `check` | Test a stated events-and-time claim against the rate a setup delivers |
| `deviation` | Plan bins along an erfc deviation curve, testing against the quantum value or a measured control bin |
| `plot` | Plot S and run time against noise strength |
| `presets` | List published experiments to start a plan from |

Common options: `--preset` (start from a published experiment), `--n` (cycle length), `--rate` (event source rate in Hz), `--eff` (detector efficiencies, comma separated), `--duty`, `--overhead` (seconds per context), `--alloc equal|optimal`, `--final` (post-select on a qutrit state, e.g. `1,0,0`).

## Example: how much noise a KCBS test tolerates

```
python -m ctxplan plan --rate 3500 --noise 0,0.1,0.2,0.3,0.4
```

```
5-cycle witness: noncontextual bound -3, quantum bound -3.9443
S reaches the noncontextual bound at depolarizing noise 0.4146

  noise        S   kept      events    sigma      k   run time
  0.000  -3.9443  1.000         265   0.1889    5.0      0.1 s
  0.100  -3.7165  1.000         545   0.1433    5.0      0.2 s
  0.200  -3.4888  1.000    1.34e+03   0.0978    5.0      0.4 s
  0.300  -3.2610  1.000    5.27e+03   0.0522    5.0      1.5 s
  0.400  -3.0332  1.000    3.58e+05   0.0066    5.0    102.2 s
```

![S and run time against depolarizing noise](docs/kcbs_noise.png)

The 3,500 Hz rate is roughly the heralded single-photon rate of the first photonic KCBS test (Lapkiewicz et al., Nature 474, 490, 2011). Counting time is not the hard part of such a test. Holding the noise well below the crossover is.

## Start from a published experiment

```
python -m ctxplan presets
python -m ctxplan plan --preset lapkiewicz2011
python -m ctxplan plan --preset malinowski2018 --rate 200
```

| Preset | Platform | Reported S | Rate | Noise that reproduces S |
|---|---|---:|---|---:|
| `lapkiewicz2011` | Heralded single photons (Nature 474, 490, 2011) | -3.893(6) | about 3,500 Hz | 0.0225 |
| `malinowski2018` | Single 40Ca+ ion (Phys. Rev. A 98, 050102, 2018) | -3.926(14) | not published | 0.0080 |

A preset turns the value an experiment reported into the depolarizing noise strength that reproduces it, so a plan starts from what a real setup achieved. That strength summarises all of the experiment's imperfections; it is not a measured physical noise. Where a paper gives no rate, pass your own with `--rate`.

## Post-selection can fake a violation

```
python -m ctxplan plan --noise 0 --final 1,0,0
```

Post-selecting on the KCBS state reproduces the full quantum value S = -3.944 even when the input is the maximally mixed state, which carries no contextuality at all. Whenever `--final` is used, `ctxplan` reports the value post-selection produces on its own and warns if that value already crosses the bound. A proposal that post-selects (for example through a heralded or success-postselected gate) has to show that its selection cannot generate the effect it reports.

## Example: checking a published proposal

[examples/pruning_as_rendering.md](examples/pruning_as_rendering.md) applies `ctxplan` to the KCBS protocol proposed in Staley, "Pruning as Rendering" (aiXiv 260519.000007, 2026). The check finds that the stated run times are inconsistent with the stated rate, and it shows which bins of the proposed sweep carry the information.

## What a web version could look like

These are concept mockups of a web front end for ctxplan; the package itself runs from the command line. Every number in them comes from ctxplan's own model and matches what the commands above print.

Plan: pick a published experiment or describe your own setup, and see the witness value, the events needed and the run time update together.

<img src="docs/ui-plan.png" alt="Concept mockup: planning screen with setup inputs, expected S, events needed and run time" width="820">

Check a claim: test a stated "N events in T minutes" against the rate the setup delivers, using the worked example's numbers.

<img src="docs/ui-check.png" alt="Concept mockup: claim check showing a setup 180 times faster than the claim" width="820">

Bin sweep: see which bins of a deviation curve carry the information and where the run time goes, with the post-selection warning.

<img src="docs/ui-sweep.png" alt="Concept mockup: bin sweep where the last bin takes 99 percent of the time" width="820">

## Limits

- The qutrit model is ideal apart from the chosen noise channel. Real setups add effects such as imperfect compatibility between sequential measurements. Those can be approximated through the noise strength, but they are not modelled from first principles.
- The deviation curve is a planning input taken from the proposal being checked, not a physical prediction of this package.
- The statistics assume independent events and a fixed allocation. They do not model drift or adaptive scheduling.

## Author

Ian Staley. MIT License.
