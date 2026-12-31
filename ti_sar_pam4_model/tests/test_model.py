"""Unit tests: python3 -m unittest discover -s tests   (run from the model folder)."""
import os
import sys
import unittest
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ti_sar_model as tm  # noqa: E402

IDEAL_SLICE = dict(comp_offset_sigma=0.0, comp_noise_sigma=0.0, dac_unit_sigma=0.0,
                   c_sample=0.0, tau=0.0)
IDEAL_TI = dict(os_sigma=0.0, gain_sigma=0.0, skew_sigma=0.0, jitter_sigma=0.0, fe_noise_sigma=0.0)


def ideal_ti(slice_kw=None, **kw):
    sp = tm.SliceParams(**dict(IDEAL_SLICE, **(slice_kw or {})))
    return tm.TIParams(slice=sp, **dict(IDEAL_TI, **kw))


class TestQuantizer(unittest.TestCase):
    def test_ideal_sar_sndr(self):
        for nb in (5, 6, 7, 8):
            sp = tm.SliceParams(nbits=nb, **IDEAL_SLICE)
            r = tm.sine_test_slice(tm.SARSlice(sp, 0.875e9), npts=16384, amp_dbfs=-0.01)
            ideal = 6.02 * nb + 1.76
            self.assertLess(abs(r["sndr_db"] - ideal), 0.5, (nb, r["sndr_db"], ideal))

    def test_ideal_codes_exact(self):
        sp = tm.SliceParams(nbits=6, **IDEAL_SLICE)
        x = (np.arange(64) - 32 + 0.5) * sp.lsb  # code centres
        y = tm.sar_convert(x, sp, tm.draw_slice_die(sp, np.random.default_rng(0))["weights"][0],
                           np.zeros(6), np.random.default_rng(0), 1.0)
        np.testing.assert_allclose(y, x, atol=1e-12)

    def test_ideal_ti_array_matches_slice(self):
        r = tm.sine_test_ti(tm.TIADC(ideal_ti()), amp_dbfs=-0.01)
        self.assertLess(abs(r["sndr_db"] - (6.02 * 6 + 1.76)), 0.5)


class TestSkew(unittest.TestCase):
    def test_skew_only_vs_analytic(self):
        for sigma in (100e-15, 200e-15, 400e-15):
            p = ideal_ti({"quantize": False}, skew_sigma=sigma)
            adc = tm.TIADC(p, seed=3)
            r = tm.sine_test_ti(adc)
            ana = tm.sndr_skew_analytic(r["fin_hz"], sigma)
            self.assertLess(abs(r["sndr_db"] - ana), 1.5, (sigma, r["sndr_db"], ana))
            # against the realised rms skew of this die it should be much closer
            ana_real = tm.sndr_skew_analytic(r["fin_hz"], np.sqrt(np.mean(adc.skew ** 2)))
            self.assertLess(abs(r["sndr_db"] - ana_real), 0.5)

    def test_jitter_only_vs_analytic(self):
        p = ideal_ti({"quantize": False}, jitter_sigma=150e-15)
        r = tm.sine_test_ti(tm.TIADC(p))
        self.assertLess(abs(r["sndr_db"] - tm.sndr_skew_analytic(r["fin_hz"], 150e-15)), 0.5)


class TestMetastability(unittest.TestCase):
    def test_no_timeout_with_ample_time(self):
        sp = tm.SliceParams()
        rng = np.random.default_rng(1)
        vin = rng.uniform(-0.3, 0.3, 100_000)
        d = tm.draw_slice_die(sp, np.random.default_rng(0))
        _, info = tm.sar_convert(vin, sp, d["weights"][0], d["comp_os"][0], rng, 1e-6,
                                 return_info=True)
        self.assertEqual(int(np.sum(info["timeout_bit"] >= 0)), 0)

    def test_midcode_bounds_error(self):
        sp = tm.SliceParams(comp_noise_sigma=0.0, comp_offset_sigma=0.0, dac_unit_sigma=0.0)
        rng = np.random.default_rng(2)
        vin = rng.uniform(-0.29, 0.29, 200_000)
        d = tm.draw_slice_die(sp, np.random.default_rng(0))
        # very short window: time runs out around bit 3, where forced zeros
        # throw away up to 2^(N-3) LSB but mid-code keeps the tested threshold
        t_short = 3 * sp.t_bit + 1 * sp.tau
        errs = {}
        for mode in ("zeros", "midcode"):
            y, info = tm.sar_convert(vin, replace(sp, meta_mode=mode), d["weights"][0],
                                     d["comp_os"][0], np.random.default_rng(3), t_short,
                                     return_info=True)
            self.assertGreater(int(np.sum(info["timeout_bit"] >= 0)), 0)
            e = np.abs(y - vin) / sp.lsb
            errs[mode] = (e.max(), e.mean())
        # mid-code forcing: error = residue of the timed-out bit + 0.5 LSB. That
        # residue is usually small but not always (time can run out on a fast
        # decision after slow earlier ones), so compare rates, not a hard bound.
        self.assertLess(errs["midcode"][0], errs["zeros"][0])
        self.assertLess(errs["midcode"][1], 0.5 * errs["zeros"][1])


class TestChannel(unittest.TestCase):
    def test_loss_at_nyquist(self):
        for loss in (10, 20, 30):
            h = tm.channel_tf(np.array([28e9]), tm.ChannelParams(loss_db=loss))
            self.assertAlmostEqual(float(-20 * np.log10(abs(h[0]))), loss, places=6)

    def test_dc_gain_and_causality(self):
        pr = tm.pulse_response(tm.ChannelParams(loss_db=25), f_th=35e9)
        p, ipk = pr["p"], pr["ipk"]
        # pulse area ~ T (DC gain 1)
        self.assertAlmostEqual(p.sum() * (pr["t"][1] - pr["t"][0]) * 56e9, 1.0, places=3)
        # causal: essentially nothing in the last 10% of the window (wrapped negative time)
        self.assertLess(np.abs(p[int(0.9 * len(p)):]).max(), 1e-3 * p[ipk])


class TestPAM4(unittest.TestCase):
    def test_zero_impairment_no_channel_no_errors(self):
        adc = tm.TIADC(ideal_ti(f_th=None))
        r = tm.pam4_link(adc, None, tm.LinkParams(n_sym=200_000, n_train=20_000, dfe_taps=0))
        self.assertEqual(r["n_sym_err"], 0)
        self.assertEqual(r["n_bit_err"], 0)
        r = tm.pam4_link(adc, None, tm.LinkParams(n_sym=200_000, n_train=20_000, dfe_taps=1))
        self.assertEqual(r["n_sym_err"], 0)

    def test_ber_estimate_matches_count_awgn(self):
        # ideal (unquantised) ADC, no channel, Gaussian noise: counted SER must
        # match 1.5*Q(sqrt(SNR/5)) within a factor 1.3 at SER ~1e-3..1e-2
        for sig in (0.05, 0.065):
            lp = tm.LinkParams(n_sym=400_000, n_train=40_000, dfe_taps=0, awgn_sigma=sig)
            r = tm.pam4_link(None, None, lp, vfs=0.6)
            self.assertGreater(r["n_sym_err"], 200)
            ratio = r["ser_counted"] / r["ser_gauss"]
            self.assertTrue(1 / 1.3 < ratio < 1.3, (sig, r["ser_counted"], r["ser_gauss"]))
            self.assertTrue(1 / 1.3 < r["ber_counted"] / r["ber_gauss"] < 1.3)

    def test_ber_estimate_matches_genie_count_with_channel(self):
        adc = tm.TIADC(tm.TIParams(slice=tm.SliceParams(comp_noise_sigma=6e-3)), seed=0)
        r = tm.pam4_link(adc, tm.ChannelParams(loss_db=30), tm.LinkParams(n_sym=300_000))
        self.assertGreater(r["ser_genie"] * r["n_test_sym"], 30)
        ratio = r["ser_genie"] / r["ser_gauss"]
        self.assertTrue(1 / 3 < ratio < 3, ratio)

    def test_ber_relation(self):
        snr = 5.0 / 0.3 ** 2
        self.assertAlmostEqual(float(tm.pam4_ber_from_snr(snr)),
                               0.75 * float(tm.qfunc(1 / 0.3)), places=15)


class TestDeterminism(unittest.TestCase):
    def test_seeds(self):
        p = tm.TIParams()
        r1 = tm.sine_test_ti(tm.TIADC(p, seed=5), seed=9)
        r2 = tm.sine_test_ti(tm.TIADC(p, seed=5), seed=9)
        self.assertEqual(r1["sndr_db"], r2["sndr_db"])
        lp = tm.LinkParams(n_sym=50_000, n_train=10_000)
        a = tm.pam4_link(tm.TIADC(p, seed=1), tm.ChannelParams(loss_db=20), lp, seed=4)
        b = tm.pam4_link(tm.TIADC(p, seed=1), tm.ChannelParams(loss_db=20), lp, seed=4)
        self.assertEqual(a["snr_db"], b["snr_db"])
        self.assertEqual(a["ffe"], b["ffe"])
        c = tm.sine_test_ti(tm.TIADC(p, seed=6), seed=9)
        self.assertNotEqual(r1["sndr_db"], c["sndr_db"])


if __name__ == "__main__":
    unittest.main()
