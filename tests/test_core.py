import unittest

import numpy as np

from penumbra_lab.core import (
    batch_union,
    brute_force_min_k,
    cauchy_slack,
    certify,
    certify_rows,
    gen_keys_queries,
    optimal_k,
    output_error,
    point_est,
    quantize_keys,
    scores,
    shadow_ub,
    stale_shadow,
    tree_ub,
)


class TestBounds(unittest.TestCase):
    def setUp(self):
        self.K, self.Q, self.labels = gen_keys_queries(n=1024, nq=16, seed=1)
        self.S = scores(self.K, self.Q)

    def test_shadow_ub_is_sound(self):
        for bits in (1, 2, 3, 4, 6, 8):
            ub = shadow_ub(self.K, self.Q, bits)
            self.assertTrue(np.all(ub >= self.S - 1e-9), f"bits={bits}")

    def test_shadow_ub_sound_with_clipping(self):
        for clip in (0.5, 0.7, 0.9):
            ub = shadow_ub(self.K, self.Q, 4, clip=clip)
            self.assertTrue(np.all(ub >= self.S - 1e-9), f"clip={clip}")

    def test_tree_ub_is_sound(self):
        for chunk in (8, 64, 256):
            ub = tree_ub(self.K, self.Q, self.labels, chunk=chunk)
            self.assertTrue(np.all(ub >= self.S - 1e-9), f"chunk={chunk}")
        ub = tree_ub(self.K, self.Q, self.labels, chunk=64, semantic=False)
        self.assertTrue(np.all(ub >= self.S - 1e-9))

    def test_error_norm_shrinks_with_bits(self):
        errs = [quantize_keys(self.K, b)[1].mean() for b in (2, 3, 4, 6, 8)]
        self.assertTrue(all(a > b for a, b in zip(errs, errs[1:])))

    def test_point_estimate_is_not_a_bound(self):
        est = point_est(self.K, self.Q, 4)
        self.assertTrue(np.any(est < self.S - 1e-9))

    def test_zbound_at_sqrt_d_equals_deterministic(self):
        d = self.K.shape[1]
        a = shadow_ub(self.K, self.Q, 4)
        b = shadow_ub(self.K, self.Q, 4, z=np.sqrt(d))
        self.assertTrue(np.allclose(a, b))


class TestCertificate(unittest.TestCase):
    def setUp(self):
        self.K, self.Q, self.labels = gen_keys_queries(n=2048, nq=16, seed=2)
        self.S = scores(self.K, self.Q)

    def test_certificate_never_violates(self):
        for tau in (0.5, 0.9, 0.99):
            for bits in (2, 4, 8):
                st = certify_rows(self.S, shadow_ub(self.K, self.Q, bits), tau)
                self.assertEqual(st["violation_rate"], 0.0)
                self.assertGreaterEqual(st["min_mass"], tau - 1e-12)

    def test_oracle_is_lower_bound(self):
        tau = 0.9
        oracle = certify_rows(self.S, self.S, tau)["exact_frac"]
        for bits in (2, 3, 4, 6):
            frac = certify_rows(
                self.S, shadow_ub(self.K, self.Q, bits), tau)["exact_frac"]
            self.assertGreaterEqual(frac, oracle - 1e-12)

    def test_more_bits_not_worse_on_average(self):
        tau = 0.9
        fracs = [certify_rows(self.S, shadow_ub(self.K, self.Q, b), tau)
                 ["exact_frac"] for b in (2, 3, 4, 6, 8)]
        self.assertTrue(all(a >= b - 0.02 for a, b in zip(fracs, fracs[1:])))

    def test_higher_tau_needs_more_exact(self):
        ub = shadow_ub(self.K, self.Q, 4)
        fracs = [certify_rows(self.S, ub, t)["exact_frac"]
                 for t in (0.5, 0.8, 0.9, 0.99)]
        self.assertTrue(all(a <= b for a, b in zip(fracs, fracs[1:])))

    def test_greedy_near_brute_force(self):
        r = np.random.default_rng(3)
        gaps = []
        for _ in range(30):
            K, Q, _ = gen_keys_queries(n=16, clusters=4, nq=1,
                                       seed=int(r.integers(1e6)))
            s = scores(K, Q)[0]
            ub = shadow_ub(K, Q, 3)[0]
            k_greedy, _, _ = certify(s, ub, 0.9)
            k_opt = brute_force_min_k(s, ub, 0.9)
            gaps.append(k_greedy - k_opt)
        self.assertTrue(all(g >= 0 for g in gaps))
        self.assertLessEqual(np.mean(gaps), 1.0)

    def test_optimal_k_matches_brute_force(self):
        r = np.random.default_rng(11)
        for _ in range(25):
            s = r.normal(0, 2, 14)
            ub = s + np.abs(r.normal(0, 2, 14))
            self.assertEqual(optimal_k(s, ub, 0.9),
                             brute_force_min_k(s, ub, 0.9))

    def test_unsound_point_selection_can_violate(self):
        # Selecting by point estimate as if it were exact must sometimes
        # keep less than tau true mass (otherwise the error norm is free).
        st = certify_rows(self.S, point_est(self.K, self.Q, 2), 0.9)
        self.assertGreater(st["violation_rate"], 0.0)


class TestExperiments(unittest.TestCase):
    def test_cauchy_slack_scales_inverse_sqrt_d(self):
        for d in (16, 64, 256):
            st = cauchy_slack(d=d, trials=8000, seed=4)
            self.assertAlmostEqual(st["mean"] / st["inv_sqrt_d"], 0.8, delta=0.15)

    def test_stale_shadow_breaks_certificate(self):
        K, Q, _ = gen_keys_queries(n=2048, nq=32, seed=5)
        fresh = stale_shadow(K, Q, 4, drift=0.0, seed=5)
        # Certificate slack absorbs moderate drift; large drift breaks it.
        stale = stale_shadow(K, Q, 4, drift=1.0, seed=5)
        self.assertEqual(fresh["violation_rate"], 0.0)
        self.assertGreater(stale["violation_rate"], 0.0)

    def test_inflated_error_norm_restores_soundness_mostly(self):
        K, Q, _ = gen_keys_queries(n=2048, nq=32, seed=5)
        st = stale_shadow(K, Q, 4, drift=0.1, seed=5, inflate=True)
        self.assertLess(st["violation_rate"], 0.2)

    def test_batch_union_at_least_per_row(self):
        K, Q, _ = gen_keys_queries(n=2048, nq=16, seed=6)
        st = batch_union(K, Q, 4)
        self.assertGreaterEqual(st["union"], st["per_row"])
        self.assertLessEqual(st["union"], 1.0)

    def test_output_error_decreases_with_tau(self):
        K, Q, _ = gen_keys_queries(n=2048, nq=16, seed=7)
        r = np.random.default_rng(7)
        V = r.normal(size=(K.shape[0], 32))
        e_lo = output_error(K, Q, V, 4, tau=0.5)
        e_hi = output_error(K, Q, V, 4, tau=0.99)
        self.assertLess(e_hi, e_lo)

    def test_deterministic_seed(self):
        K1, Q1, _ = gen_keys_queries(seed=8)
        K2, Q2, _ = gen_keys_queries(seed=8)
        self.assertTrue(np.array_equal(K1, K2))
        self.assertTrue(np.array_equal(Q1, Q2))


if __name__ == "__main__":
    unittest.main()
