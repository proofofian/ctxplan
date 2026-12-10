import json
import math
import unittest

import numpy as np

from ctxplan import CycleWitness, Setup, crossover, depolarize, dephase, plan_bin, postselection_baseline
from ctxplan import stats
from ctxplan.__main__ import main
from ctxplan.ansatz import erfc_curve, symmetric_correlators
from ctxplan.rates import format_duration, implied_rate_hz, runtime_s


class WitnessTests(unittest.TestCase):
    def test_kcbs_bounds(self):
        w = CycleWitness(5)
        self.assertEqual(w.nc_bound, -3)
        self.assertAlmostEqual(w.quantum_bound, 5 - 4 * math.sqrt(5), places=12)

    def test_neighbours_orthogonal_and_unit(self):
        for n in (5, 7, 9):
            v = CycleWitness(n).vectors()
            for j in range(n):
                self.assertAlmostEqual(np.linalg.norm(v[j]), 1.0, places=12)
                self.assertAlmostEqual(v[j] @ v[(j + 1) % n], 0.0, places=12)

    def test_ideal_state_reaches_quantum_bound(self):
        for n in (5, 7, 9, 11):
            w = CycleWitness(n)
            self.assertAlmostEqual(w.value(w.ideal_state()), w.quantum_bound, places=10)
            self.assertLess(w.quantum_bound, w.nc_bound)

    def test_rejects_even_and_small_n(self):
        for n in (3, 4, 6):
            with self.assertRaises(ValueError):
                CycleWitness(n)

    def test_mixed_state_does_not_violate(self):
        w = CycleWitness(5)
        self.assertGreater(w.value(np.eye(3) / 3), w.nc_bound)


class NoiseTests(unittest.TestCase):
    def test_depolarizing_crossover_matches_closed_form(self):
        # p_j = (1 - lam) c/(1+c) + lam/3 and the bound is reached at p = (n-1)/(2n)
        w = CycleWitness(5)
        c = math.cos(math.pi / 5)
        p0 = c / (1 + c)
        expected = (p0 - 0.4) / (p0 - 1 / 3)
        self.assertAlmostEqual(crossover(w), expected, places=8)

    def test_dephasing_default_basis_reduces_violation(self):
        w = CycleWitness(5)
        self.assertGreater(w.value(dephase(w.ideal_state(), 1.0)), w.nc_bound)

    def test_dephasing_in_state_basis_changes_nothing(self):
        w = CycleWitness(5)
        rho = dephase(w.ideal_state(), 1.0, np.eye(3))
        self.assertAlmostEqual(w.value(rho), w.quantum_bound, places=10)

    def test_trace_preserved(self):
        w = CycleWitness(5)
        for rho in (depolarize(w.ideal_state(), 0.3), dephase(w.ideal_state(), 0.3)):
            self.assertAlmostEqual(np.trace(rho).real, 1.0, places=12)


class PostSelectionTests(unittest.TestCase):
    def test_postselection_alone_can_fake_full_violation(self):
        # A state with no contextuality, post-selected on the KCBS state,
        # reproduces the full quantum value. This is the hazard the tool warns about.
        w = CycleWitness(5)
        final = w.ideal_state()
        self.assertAlmostEqual(postselection_baseline(w, final), w.quantum_bound, places=10)

    def test_kept_fraction_reported(self):
        w = CycleWitness(5)
        E, q = w.correlators(np.eye(3) / 3, w.ideal_state())
        self.assertTrue(np.all(q > 0) and np.all(q < 1))


class StatsTests(unittest.TestCase):
    def test_events_needed_hits_target_sigma(self):
        w = CycleWitness(5)
        E, _ = w.correlators(depolarize(w.ideal_state(), 0.2))
        for scheme in ("equal", "optimal"):
            T = stats.events_needed(E, w.nc_bound, 5.0, scheme)
            sig = stats.sigma(E, stats.allocation(E, T, scheme))
            self.assertAlmostEqual((w.nc_bound - E.sum()) / sig, 5.0, places=8)

    def test_optimal_never_worse_than_equal(self):
        E = np.array([-0.9, -0.5, -0.7, -0.99, -0.2])
        self.assertLessEqual(stats.events_needed(E, -2.0, scheme="optimal"),
                             stats.events_needed(E, -2.0, scheme="equal"))

    def test_no_violation_needs_infinite_events(self):
        E = np.full(5, -0.5)
        self.assertTrue(math.isinf(stats.events_needed(E, -3.0)))

    def test_paired_doubles_events(self):
        E = np.full(5, -0.75)
        a = stats.events_needed(E, -3.94, side="either")
        b = stats.events_needed(E, -3.94, side="either", paired=True)
        self.assertAlmostEqual(b / a, 2.0)

    def test_monte_carlo_agrees_with_sigma(self):
        w = CycleWitness(5)
        E, _ = w.correlators(depolarize(w.ideal_state(), 0.1))
        N = 2000
        sims = stats.monte_carlo(E, N, trials=4000, seed=7)
        self.assertAlmostEqual(sims.mean(), E.sum(), delta=0.005)
        self.assertAlmostEqual(sims.std(), stats.sigma(E, N), delta=0.1 * stats.sigma(E, N))


class RateTests(unittest.TestCase):
    def test_event_rate_and_runtime(self):
        s = Setup(1e5, [0.5, 0.5], duty_cycle=0.8, overhead_per_context_s=10)
        self.assertAlmostEqual(s.event_rate(kept=0.5), 1e4)
        self.assertAlmostEqual(runtime_s([1e4, 1e4], [1e4, 1e4], s), 22.0)

    def test_paper_runtime_claim(self):
        # 10^6 events in 30 minutes needs about 556 Hz, not 100 kHz.
        self.assertAlmostEqual(implied_rate_hz(1e6, 1800), 555.5555, places=3)

    def test_format(self):
        self.assertEqual(format_duration(10), "10.0 s")
        self.assertEqual(format_duration(math.inf), "never")
        self.assertIn("years", format_duration(1e12))

    def test_bad_setup(self):
        with self.assertRaises(ValueError):
            Setup(0)
        with self.assertRaises(ValueError):
            Setup(1e5, [1.5])


class PlanTests(unittest.TestCase):
    def test_fixed_events_and_target_sigma_agree(self):
        w, s = CycleWitness(5), Setup(1e4)
        a = plan_bin(w, s, 0.1, k_sigma=4.0)
        b = plan_bin(w, s, 0.1, k_sigma=None, events=a.events)
        self.assertAlmostEqual(b.k_sigma, 4.0, places=8)
        self.assertAlmostEqual(a.runtime_s, a.events / 1e4)

    def test_bin_past_crossover_is_never(self):
        r = plan_bin(CycleWitness(5), Setup(1e4), 0.6)
        self.assertTrue(math.isinf(r.runtime_s))


class AnsatzTests(unittest.TestCase):
    def test_limits_and_centre(self):
        w = CycleWitness(5)
        lo = erfc_curve(-50, 2.32, 1, w.quantum_bound, w.nc_bound)
        hi = erfc_curve(50, 2.32, 1, w.quantum_bound, w.nc_bound)
        mid = erfc_curve(2.32, 2.32, 1, w.quantum_bound, w.nc_bound)
        self.assertAlmostEqual(lo, w.nc_bound, places=10)
        self.assertAlmostEqual(hi, w.quantum_bound, places=10)
        self.assertAlmostEqual(mid, (w.nc_bound + w.quantum_bound) / 2, places=10)

    def test_symmetric_correlators_sum(self):
        self.assertAlmostEqual(symmetric_correlators(-3.5, 5).sum(), -3.5)


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(list(args))
        return code, buf.getvalue()

    def test_plan(self):
        code, out = self.run_cli("plan", "--noise", "0,0.1")
        self.assertEqual(code, 0)
        self.assertIn("noncontextual bound -3", out)

    def test_plan_warns_on_postselection(self):
        code, out = self.run_cli("plan", "--noise", "0", "--final", "1,0,0")
        self.assertIn("WARNING", out)

    def test_check_flags_inconsistent_claim(self):
        code, out = self.run_cli("check", "--events", "1e6", "--seconds", "1800", "--rate", "1e5")
        self.assertEqual(code, 1)
        self.assertIn("inconsistent", out)

    def test_check_accepts_consistent_claim(self):
        code, _ = self.run_cli("check", "--events", "1e6", "--seconds", "10", "--rate", "1e5")
        self.assertEqual(code, 0)

    def test_deviation(self):
        code, out = self.run_cli("deviation", "--K", "0,4", "--events", "1e6")
        self.assertEqual(code, 0)
        self.assertIn("sigma", out)


if __name__ == "__main__":
    unittest.main()


class PresetTests(unittest.TestCase):
    def test_equivalent_noise_reproduces_reported_value(self):
        from ctxplan.presets import PRESETS, equivalent_noise
        w = CycleWitness(5)
        for p in PRESETS.values():
            lam = equivalent_noise(p.reported_S)
            self.assertAlmostEqual(w.value(depolarize(w.ideal_state(), lam)), p.reported_S, places=8)

    def test_rejects_impossible_values(self):
        from ctxplan.presets import equivalent_noise
        with self.assertRaises(ValueError):
            equivalent_noise(-4.0)
        with self.assertRaises(ValueError):
            equivalent_noise(-2.5)

    def test_cli_preset_uses_published_rate(self):
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["plan", "--preset", "lapkiewicz2011", "--json"])
        out = buf.getvalue()
        self.assertIn("Lapkiewicz", out)
        rows = json.loads(out[out.index("["):])
        self.assertAlmostEqual(rows[0]["S"], -3.893, places=6)
        self.assertAlmostEqual(rows[0]["runtime_s"], rows[0]["events"] / 3500, places=6)

    def test_cli_preset_without_rate_keeps_given_rate(self):
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["plan", "--preset", "malinowski2018", "--rate", "200", "--json"])
        out = buf.getvalue()
        rows = json.loads(out[out.index("["):])
        self.assertAlmostEqual(rows[0]["runtime_s"], rows[0]["events"] / 200, places=6)
