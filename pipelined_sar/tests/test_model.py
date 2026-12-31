"""Textbook checks for the pipelined-SAR model.

Run from the topic folder:  python3 -m unittest discover -s tests
"""
import os
import sys
import unittest
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model as m  # noqa: E402

AMP = 0.995


class TestPipSAR(unittest.TestCase):
    def setUp(self):
        self.p = m.PipSARParams()

    def test_resolution_bookkeeping(self):
        self.assertEqual(self.p.n_total, 12)
        self.assertEqual(replace(self.p, redundancy=False).n_total, 12)
        self.assertEqual(self.p.gain, 32)

    def test_ideal_sndr_6p02N(self):
        r = m.run(self.p, amp=AMP)
        self.assertAlmostEqual(r["sndr"], m.sndr_ideal(12) + 20 * np.log10(AMP), delta=0.5)

    def test_ideal_without_redundancy_same(self):
        r = m.run(replace(self.p, redundancy=False), amp=AMP)
        self.assertAlmostEqual(r["sndr"], m.sndr_ideal(12) + 20 * np.log10(AMP), delta=0.5)

    def test_noise_formula(self):
        s = 300e-6
        r = m.run(replace(self.p, ra_noise=s), amp=AMP)
        self.assertAlmostEqual(r["snr"], m.snr_with_noise(self.p, AMP, s), delta=0.5)

    def test_ktc_same_as_ra_noise(self):
        # input-referred noise is input-referred, wherever it is injected
        a = m.run(replace(self.p, samp_noise=300e-6), amp=AMP)["snr"]
        b = m.run(replace(self.p, ra_noise=300e-6), amp=AMP)["snr"]
        self.assertAlmostEqual(a, b, delta=0.3)

    def test_gain_error_formula(self):
        for e in (0.01, 0.03):
            r = m.run(replace(self.p, gain_err=e), amp=AMP)
            self.assertAlmostEqual(r["sndr"], m.sndr_gain_error(self.p, AMP, e), delta=1.0)

    def test_lms_calibration_recovers(self):
        p = replace(self.p, gain_err=0.05, dither=True)
        nocal = m.run(p, amp=AMP)["sndr"]
        cal = m.run(p, amp=AMP, cal=True)
        self.assertLess(nocal, 65.0)
        self.assertGreater(cal["sndr"], m.sndr_ideal(12) - 1.0)
        self.assertAlmostEqual(cal["g_est"] / (p.gain * 1.05), 1.0, delta=3e-3)

    def test_redundancy_tolerates_offset_below_half_lsb1(self):
        r = m.run(replace(self.p, cmp1_offset=0.45), amp=AMP)
        self.assertAlmostEqual(r["sndr"], m.sndr_ideal(12), delta=0.5)
        self.assertEqual(r["over_frac"], 0.0)

    def test_no_redundancy_fails_with_offset(self):
        r = m.run(replace(self.p, redundancy=False, cmp1_offset=0.2), amp=AMP)
        self.assertLess(r["sndr"], 60.0)

    def test_offset_beyond_margin_overranges(self):
        r = m.run(replace(self.p, cmp1_offset=0.7), amp=AMP)
        self.assertGreater(r["over_frac"], 0.0)
        self.assertLess(r["sndr"], 65.0)

    def test_dither_eats_redundancy(self):
        # 0.25 LSB1 dither leaves 0.25 LSB1 of offset margin
        p = replace(self.p, dither=True, gain_err=0.0)
        ok = m.run(replace(p, cmp1_offset=0.2), amp=AMP, cal=True)["sndr"]
        bad = m.run(replace(p, cmp1_offset=0.4), amp=AMP, cal=True)["sndr"]
        self.assertGreater(ok, 73.0)
        self.assertLess(bad, 65.0)

    def test_comparator_noise_absorbed(self):
        r = m.run(replace(self.p, cmp1_noise=0.05), amp=AMP)
        self.assertGreater(r["sndr"], m.sndr_ideal(12) - 0.5)

    def test_dac_mismatch_degrades(self):
        r = m.run(replace(self.p, dac1_mismatch=0.01), amp=AMP)
        self.assertLess(r["sndr"], 66.0)

    def test_deterministic(self):
        p = replace(self.p, ra_noise=1e-4, dac1_mismatch=0.002, cmp1_noise=0.05)
        a = m.run(p, amp=AMP)["y"]
        b = m.run(p, amp=AMP)["y"]
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
