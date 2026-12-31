"""Textbook checks for the time-domain ADC models.

Run from the topic folder:  python3 -m unittest discover -s tests
"""
import os
import sys
import unittest
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model as m  # noqa: E402

N = 2 ** 15


def sndr(y, p, k, window="hann", bw=None):
    return m.spectrum_metrics(y, p.fs, p.bw if bw is None else bw, k, window=window)


class TestSpectrum(unittest.TestCase):
    def test_ideal_quantizer_6p02N(self):
        # rounding quantizer, full-scale coherent sine: SNDR = 6.02 N + 1.76
        n = 2 ** 14
        k = m.coherent_bin(1.0, n, 0.1)
        x = np.sin(2 * np.pi * k * np.arange(n) / n)
        for bits in (6, 8, 10, 12):
            lsb = 2 / 2 ** bits
            q = np.clip(np.floor(x / lsb) + 0.5, -2 ** (bits - 1) + 0.5, 2 ** (bits - 1) - 0.5) * lsb
            r = m.spectrum_metrics(q, 1.0, 0.5, k, window="rect")
            self.assertAlmostEqual(r["sndr"], 6.02 * bits + 1.76, delta=0.5)

    def test_hann_window_white_noise(self):
        # windowed SNR of a sine in white noise equals the analytic value
        rng = np.random.default_rng(0)
        n = 2 ** 15
        k = m.coherent_bin(1.0, n, 0.05)
        sigma = 1e-3
        x = 0.5 * np.sin(2 * np.pi * k * np.arange(n) / n) + sigma * rng.standard_normal(n)
        r = m.spectrum_metrics(x, 1.0, 0.5, k)
        self.assertAlmostEqual(r["snr"], 10 * np.log10(0.125 / sigma ** 2), delta=0.3)


class TestVCO(unittest.TestCase):
    def setUp(self):
        self.p = m.VCOParams()

    def test_first_order_shaping_sqnr(self):
        y, k = m.vco_adc_open(self.p, n=N, amp=0.9)
        self.assertAlmostEqual(sndr(y, self.p, k)["sndr"], m.sqnr_first_order(self.p, 0.9), delta=2.5)

    def test_first_order_slope_9db_per_octave(self):
        out = []
        for osr in (16, 64):
            p = replace(self.p, bw=self.p.fs / (2 * osr))
            y, k = m.vco_adc_open(p, n=N, amp=0.9)
            out.append(sndr(y, p, k)["sndr"])
        slope = (out[1] - out[0]) / 2
        self.assertAlmostEqual(slope, 9.03, delta=1.5)

    def test_closed_loop_second_order(self):
        y, k = m.vco_adc_closed(self.p, n=N, amp=0.9)
        self.assertAlmostEqual(sndr(y, self.p, k)["sndr"], m.sqnr_second_order(self.p, 0.9), delta=2.5)

    def test_closed_loop_slope_15db_per_octave(self):
        out = []
        for osr in (16, 64):
            p = replace(self.p, bw=self.p.fs / (2 * osr))
            y, k = m.vco_adc_closed(p, n=N, amp=0.9)
            out.append(sndr(y, p, k)["sndr"])
        self.assertAlmostEqual((out[1] - out[0]) / 2, 15.05, delta=2.0)

    def test_hd3_matches_cubic_theory(self):
        p = replace(self.p, a3=0.03)
        y, k = m.vco_adc_open(p, n=N, amp=0.9)
        self.assertAlmostEqual(sndr(y, p, k)["hd3"], m.hd3_open_theory(p, 0.9), delta=1.0)

    def test_loop_suppresses_nonlinearity(self):
        # the HD3 tone is created inside the loop at 3*fin, so it is suppressed by
        # |1 + L(3 fin)| ~ fs k / (2 pi 3 fin)  (= 26.5 dB here, not the 36 dB at fin)
        p = replace(self.p, a3=0.03)
        yo, k = m.vco_adc_open(p, n=N, amp=0.9)
        yc, _ = m.vco_adc_closed(p, n=N, amp=0.9)
        fin = k * p.fs / N
        expect = 20 * np.log10(p.fs * p.k_loop / (2 * np.pi * 3 * fin))
        gain = sndr(yo, p, k)["hd3"] - sndr(yc, p, k)["hd3"]
        self.assertAlmostEqual(gain, expect, delta=4.0)

    def test_phase_noise_white_open_loop(self):
        # strong phase noise dominates: SNR -> snr_phase_noise formula
        p = replace(self.p, pn_dbc=-80.0)
        y, k = m.vco_adc_open(p, n=N, amp=0.9)
        th = -10 * np.log10(10 ** (-m.snr_phase_noise(p, 0.9) / 10)
                            + 10 ** (-m.sqnr_first_order(p, 0.9) / 10))
        self.assertAlmostEqual(sndr(y, p, k)["snr"], th, delta=1.5)

    def test_phase_mismatch_is_shaped(self):
        # 10 % tap mismatch costs < 2 dB (would cost ~19 dB if it were white)
        y0, k = m.vco_adc_open(self.p, n=N, amp=0.9)
        y1, _ = m.vco_adc_open(replace(self.p, phase_mismatch=0.1), n=N, amp=0.9)
        self.assertLess(sndr(y0, self.p, k)["sndr"] - sndr(y1, self.p, k)["sndr"], 2.0)

    def test_deterministic(self):
        p = replace(self.p, pn_dbc=-90.0, phase_mismatch=0.05)
        a, _ = m.vco_adc_open(p, n=4096)
        b, _ = m.vco_adc_open(p, n=4096)
        np.testing.assert_array_equal(a, b)


class TestTDC(unittest.TestCase):
    def setUp(self):
        self.q = m.TDCParams()

    def test_ideal_tdc_6p02N(self):
        y, k, _ = m.tdc_sine(self.q)
        r = m.spectrum_metrics(y, self.q.fs, self.q.fs / 2, k, window="rect")
        self.assertAlmostEqual(r["sndr"], m.sndr_ideal(self.q.n_bits), delta=0.5)

    def test_time_noise_snr(self):
        q = replace(self.q, t_noise=10e-12)
        y, k, _ = m.tdc_sine(q)
        r = m.spectrum_metrics(y, q.fs, q.fs / 2, k, window="rect")
        self.assertAlmostEqual(r["snr"], m.snr_time_noise(q, 0.999), delta=0.7)

    def test_aperture_jitter_formula(self):
        sj = 10e-12
        q = replace(self.q, ap_jitter=sj)
        y, k, fin = m.tdc_sine(q, f_target=200e6)
        r = m.spectrum_metrics(y, q.fs, q.fs / 2, k, window="rect")
        th = -10 * np.log10(10 ** (-m.snr_aperture(fin, sj) / 10) + 10 ** (-m.sndr_ideal(8) / 10))
        self.assertAlmostEqual(r["sndr"], th, delta=0.7)

    def test_dnl_std_equals_stage_mismatch(self):
        dnl, inl = m.code_density(replace(self.q, stage_sigma=0.1))
        self.assertAlmostEqual(dnl.std(), 0.1, delta=0.015)

    def test_ideal_dnl_zero(self):
        dnl, inl = m.code_density(self.q)
        # only histogram noise: ~4100 hits/code -> std ~ 0.016 LSB
        self.assertLess(dnl.std(), 0.025)
        self.assertLess(np.abs(dnl).max(), 0.1)


if __name__ == "__main__":
    unittest.main()
