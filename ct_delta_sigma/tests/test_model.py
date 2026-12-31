"""Textbook checks for the CT delta-sigma model.

Run from the topic folder:  python3 -m unittest discover -s tests
"""
import os
import sys
import unittest
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model as m  # noqa: E402

A6 = 10 ** (-6 / 20)


class TestMath(unittest.TestCase):
    def test_expm_rotation_and_diag(self):
        A = np.array([[0.0, -1.0], [1.0, 0.0]]) * 0.7
        np.testing.assert_allclose(m.expm(A), [[np.cos(.7), -np.sin(.7)], [np.sin(.7), np.cos(.7)]],
                                   atol=1e-13)
        D = np.diag([-50.0, 0.3, 2.0])
        np.testing.assert_allclose(m.expm(D), np.diag(np.exp([-50.0, 0.3, 2.0])), rtol=1e-11)

    def test_nrz_double_integrator_textbook(self):
        # 1/s^2 with an NRZ DAC: sampled pulse response = (2n - 1)/2 for n >= 1
        # i.e.  z^-1 (1 + z^-1) / (2 (1 - z^-1)^2)
        A = np.array([[0.0, 0.0], [1.0, 0.0]])
        B = np.array([[1.0], [0.0]])
        X = m.pulse_response_basis(A, B, 0.0, 8)
        np.testing.assert_allclose(X[1:, 1], (2 * np.arange(1, 8) - 1) / 2, atol=1e-12)
        np.testing.assert_allclose(X[1:, 0], np.ones(7), atol=1e-12)   # 1/s -> z^-1/(1-z^-1)

    def test_ntf_hinf_and_causality(self):
        for opt in (False, True):
            num, den = m.synthesize_ntf(3, 16, 1.5, opt)
            w = np.linspace(0, np.pi, 4001)
            self.assertAlmostEqual(np.max(np.abs(m.ntf_eval(num, den, w))), 1.5, delta=1e-3)
            self.assertEqual(num[0], 1.0)
            self.assertEqual(den[0], 1.0)            # NTF(inf) = 1, l[0] = 0
            self.assertTrue(np.all(np.abs(np.roots(den)) < 1))

    def test_pure_differentiator_noise_gain(self):
        # (1 - z^-1)^L : in-band gain ~ pi^(2L) / ((2L+1) OSR^(2L+1))
        num = np.real(np.poly(np.ones(3)))
        den = np.array([1.0, 0, 0, 0])
        for osr in (16, 64):
            g = m.inband_noise_gain(num, den, osr)
            self.assertAlmostEqual(10 * np.log10(g), 10 * np.log10(np.pi ** 6 / (7 * osr ** 7)), delta=0.3)


class TestDesign(unittest.TestCase):
    def test_impulse_invariance_fit_exact(self):
        for eld in (0.0, 0.25, 0.5):
            d = m.design_ciff(replace(m.CTDSMParams(), eld_design=eld))
            self.assertLess(d["fit_residual"], 1e-9)
        self.assertAlmostEqual(m.design_ciff(replace(m.CTDSMParams(), eld_design=0.0))["k0"], 0.0,
                               delta=1e-9)

    def test_actual_ntf_equals_design(self):
        p = m.CTDSMParams()
        d = m.design_ciff(p)
        w = np.logspace(-3, np.log10(np.pi), 50)
        np.testing.assert_allclose(np.abs(m.ntf_actual(p, d, w)),
                                   np.abs(m.ntf_eval(d["num"], d["den"], w)), rtol=1e-8)

    def test_closed_loop_matches_dt_loop_filter(self):
        # in the simulation, y[n] + sum_k l[k] v[n-k] must equal the input-only response
        p = m.CTDSMParams()
        n = 400
        r = m.simulate(p, n=n, amp=A6)
        l = r["design"]["l"]
        lf = m.loop_filter_impulse(r["design"]["num"], r["design"]["den"], n)
        u_part = r["y"] + np.convolve(r["v"], lf)[:n]
        # input-only response: run the same CT model with the DAC forced to zero
        d = r["design"]
        A, B_dac, B_in, C = m.build_ct(p, d)
        W = m.input_drive(A, B_in, A6, 2 * np.pi * r["k_sig"] / n, n)
        Phi = m.expm(A)
        x = np.zeros(A.shape[0])
        ref = np.zeros(n)
        for i in range(n):
            ref[i] = C @ x
            x = Phi @ x + W[i]
        np.testing.assert_allclose(u_part, ref, atol=1e-8)
        self.assertEqual(len(l), 48)


class TestModulator(unittest.TestCase):
    def setUp(self):
        self.p = m.CTDSMParams()
        self.d = m.design_ciff(self.p)

    def test_sqnr_matches_linear_theory(self):
        r = m.measure_avg(self.p, amp=A6)
        th = m.sqnr_theory(self.d["num"], self.d["den"], self.p.osr, self.p.nlev, A6)
        self.assertAlmostEqual(r["sndr"], th, delta=2.0)

    def test_osr_slope_third_order(self):
        s = []
        for osr in (16, 32):
            p = replace(self.p, bw=self.p.fs / (2 * osr))
            s.append(m.measure_avg(p, amp=A6)["sndr"])
        self.assertAlmostEqual(s[1] - s[0], 21.07, delta=3.0)

    def test_stable_near_full_scale(self):
        r = m.measure(self.p, amp=10 ** (-1 / 20))
        self.assertGreater(r["sndr"], 75)
        self.assertEqual(r["overload"], 0.0)

    def test_overload_beyond_full_scale(self):
        r = m.measure(self.p, amp=10 ** (0.5 / 20))
        self.assertLess(r["sndr"], 50)

    def test_eld_needs_compensation(self):
        bad = m.measure(replace(self.p, eld_design=0.0, eld=0.6), amp=A6)["sndr"]
        good = m.measure(replace(self.p, eld_design=0.6, eld=0.6), amp=A6)["sndr"]
        self.assertLess(bad, 30)
        self.assertGreater(good, 73)

    def test_jitter_formula(self):
        p = replace(self.p, jitter=3e-12)
        r = m.measure(p, amp=A6)
        q = 10 ** (-m.measure(self.p, amp=A6)["sndr"] / 10)
        th = -10 * np.log10(q + 10 ** (-m.snr_jitter_theory(p, r["v"], A6) / 10))
        self.assertAlmostEqual(r["sndr"], th, delta=1.5)

    def test_large_gbw_and_gain_is_ideal(self):
        ideal = m.measure_avg(self.p, amp=A6)["sndr"]
        nonideal = m.measure_avg(replace(self.p, gbw=1000 * self.p.fs, a0=1e5), amp=A6)["sndr"]
        self.assertAlmostEqual(ideal, nonideal, delta=1.0)

    def test_low_gbw_degrades(self):
        r = m.measure_avg(replace(self.p, gbw=0.3 * self.p.fs), amp=A6)["sndr"]
        self.assertLess(r, 65)

    def test_deterministic(self):
        p = replace(self.p, jitter=1e-12, a0=200.0)
        a = m.measure(p, n=4096, amp=A6)["v"]
        b = m.measure(p, n=4096, amp=A6)["v"]
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
