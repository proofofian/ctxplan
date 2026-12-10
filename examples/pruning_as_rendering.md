# Example: checking the KCBS protocol in "Pruning as Rendering"

This example applies `ctxplan` to the first experimental protocol proposed in Ian Staley, "Pruning as Rendering: A Decoherent-Histories Reformulation of the Observer-Rendering Criterion in Simulation-Theoretic Quantum Mechanics", aiXiv 260519.000007 (2026), https://aixiv.science/abs/aixiv.260519.000007.

The checks below were written by the paper's author to find problems in the proposal before revision. Every number from the paper is quoted with its section.

## What the paper proposes

- A photonic KCBS test following Lapkiewicz et al. (2011), with an ancilla record erased by a Pockels cell at a delay tau. Bins are bins of tau (section 4.3).
- A predicted departure of S from the quantum value, following the erfc curve of eq. (3.8): S runs from -3 when the observer's information budget K is small to 5 - 4 sqrt(5) when it is large, centred at K = dbar with width sigma_d (section 3).
- About 10^6 heralded coincidences per tau-bin, "giving sensitivity of about 10^-3 in S", achievable "in 30 minutes at 100 kHz coincidence rates" (section 4.3).
- 8 to 12 tau-bins (section 4.3), or 10 bins taking about 30 hours (Appendix C).
- Protocol 2: 40 bins of 10^5 coincidences, about 60 hours (Appendix C).

## Check 1: run time against rate

```
python -m ctxplan check --events 1e6 --seconds 1800 --rate 1e5
```

```
Claim: 1e+06 events in 30.0 min
  needs an event rate of 555.6 Hz
  the setup gives 1e+05 Hz (source 1e+05 Hz x efficiencies x duty x kept 1)
  so the counting actually takes 10.0 s
  inconsistent: the setup is 180 times faster than the claim
```

The 100 kHz is already a coincidence rate, so no detector losses remain to account for the difference. The same arithmetic applies to Appendix C:

| Claim | Rate it needs | Time at 100 kHz |
|---|---|---|
| 10^6 per bin in 30 minutes (4.3) | 556 Hz | 10 s |
| 10 bins x 10^6 in 30 hours (Appendix C) | 93 Hz | 100 s |
| Protocol 2, 40 bins x 10^5 in 60 hours (Appendix C) | 19 Hz | 40 s |

The three stated times also disagree with each other: 10 bins at 30 minutes each is 5 hours, not 30.

A 100 kHz heralded coincidence rate is also far above what the cited experiment reached. Lapkiewicz et al. recorded about 3,500 heralded single photons per second. At that rate, 10^6 events take about 5 minutes:

```
python -m ctxplan check --events 1e6 --seconds 1800 --rate 3500
```

The proposal also post-selects on the success of its controlled-phase gate, which lowers the rate further. `--kept` takes that success fraction.

## Check 2: sensitivity per bin

At the quantum value, 10^6 events split across the five contexts give a standard deviation in S of about 3.1 x 10^-3, not 10^-3:

```
python -m ctxplan plan --noise 0 --events 1e6
```

Reaching 10^-3 takes about 9.4 x 10^6 events per bin, or 10^6 events in each of the five contexts gives about 1.4 x 10^-3.

## Check 3: which bins carry information

The paper's curve has three free parameters. Using its own reference values (dbar about log2(5) = 2.32 bits, sigma_d about one bit), and testing each bin against a long-delay control bin measured with the same number of events:

```
python -m ctxplan deviation --rate 1e5 --sigma 5 --paired --K 0:6:10
```

```
      K     S(K)  deviation       events for k   run time
  0.000  -3.0096   9.35e-01                912      0.0 s
  2.000  -3.3536   5.91e-01           1.97e+03      0.0 s
  3.333  -3.7975   1.47e-01           2.45e+04      0.2 s
  4.000  -3.9004   4.39e-02           2.54e+05      2.5 s
  4.667  -3.9353   8.94e-03           5.95e+06     59.5 s
  5.333  -3.9431   1.22e-03           3.18e+08   52.9 min
  6.000  -3.9442   1.10e-04           3.89e+10   4.5 days
```

(Some rows omitted.) If the curve held, the small-K bins would show the effect within a few thousand events. The cost is all in the tail, where the predicted deviation falls toward zero. This also means a proposal that fixes 10^6 events in every bin spends most of its budget where nothing can be resolved and too little in the bins that pin down the curve's width.

The paper does not specify how tau maps to K, so the K axis here is the curve's own parameter, not a delay setting.

## Check 4: post-selection

The controlled-phase gate in Protocol 1 is success-postselected. `ctxplan plan --final ...` shows that post-selection alone, on a state with no contextuality, can reproduce the full quantum value. The proposal should state why its gate's selection cannot shift S on its own. A control bin with the ancilla decoupled would measure this directly.

## Corrections this suggests for the paper

1. Make the rate, counts and run times agree, and use a rate the cited platform supports.
2. Replace "approximately $180k each" in the abstract with the Appendix C figures (about $180k and about $140k).
3. Settle the bin count (8 to 12 in 4.3, 10 in Appendix C).
4. State the per-bin sensitivity that 10^6 events actually give, or raise the count.
5. Add a decoupled-ancilla control bin to rule out post-selection effects.
