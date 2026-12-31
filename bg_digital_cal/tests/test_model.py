import os
import sys
import unittest

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model as m  # noqa: E402


class TestLMSBasics(unittest.TestCase):
    def test_offset_lms_misadjustment(self):
        # o_n = o_{n-1} + mu (y_n - o_{n-1}), white input: var = mu sigma^2 / (2 - mu)
        rng = np.random.default_rng(0)
        mu, sigma = 0.01, 0.1
        y = 0.02 + sigma * rng.standard_normal(300000)
        o = m.lms_offset_trajectory(y, mu)
        tail = o[5000:]
        self.assertAlmostEqual(tail.mean(), 0.02, delta=3e-3)
        self.assertAlmostEqual(np.var(tail) / (mu * sigma ** 2 / (2 - mu)), 1.0, delta=0.1)

    def test_differentiator(self):
        h = m.diff_fir()
        n = np.arange(400)
        w = 2 * np.pi * 0.3
        d = np.convolve(np.sin(w * n), h, mode='same')
        np.testing.assert_allclose(d[50:350], w * np.cos(w * n[50:350]), atol=0.01 * w)


class TestTIADC(unittest.TestCase):
    def test_offset_gain_converge(self):
        p = m.ti_params(skew_sigma=0.0)
        n = 1 << 21
        mis = m.ti_draw_mismatch(p, seed=3)
        y, ref = m.ti_adc_samples(p, mis, n, m.BandNoise(p, n, seed=3))
        _, h, _ = m.ti_calibrate(y, p, ref=ref, enable=('offset', 'gain'))
        ic = m.ideal_corrections(mis)
        np.testing.assert_allclose(h['o'][-1], ic['o'], atol=3e-4)   # 0.3 mV of 1 V FS
        # time-average the noisy LMS estimate over the last 500 blocks (0.5 M samples)
        np.testing.assert_allclose(h['c'][-500:].mean(axis=0), ic['c'], atol=2e-3)
        self.assertGreater(h['sndr'][-100:].mean(), m.sndr_db(ref, y - ref) + 15)

    def test_skew_error_signal_sign(self):
        # e_m = C(m-1,m) - C(m,m+1) ~ R'(Ts) (2 r_m - r_{m-1} - r_{m+1}), R' < 0
        p = m.ti_params(offset_sigma=0, gain_sigma=0, noise_sigma=0)
        n = 1 << 20
        mis = dict(offset=np.zeros(4), gain=np.ones(4), skew=np.array([0, 2e-12, 0, 0]))
        y, _ = m.ti_adc_samples(p, mis, n, m.BandNoise(p, n, seed=1))
        prod = y[:-1] * y[1:]
        C = np.array([prod[q::4].mean() for q in range(4)])
        e = np.roll(C, 1) - C
        self.assertLess(e[1], 0)         # channel 1 late: rho(0,1) falls, rho(1,2) rises
        self.assertGreater(e[2], 0)
        self.assertGreater(e[0], 0)

    def test_skew_loop_moves_toward_truth(self):
        p = m.ti_params(offset_sigma=0, gain_sigma=0, skew_sigma=3e-12)
        n = 1 << 22
        mis = m.ti_draw_mismatch(p, seed=2)
        y, ref = m.ti_adc_samples(p, mis, n, m.BandNoise(p, n, seed=2))
        _, h, _ = m.ti_calibrate(y, p, ref=ref, mu_s=3e-4, enable=('skew',))
        ic = m.ideal_corrections(mis)
        e0 = np.sqrt(np.mean(ic['d'][1:] ** 2))
        e1 = np.sqrt(np.mean((h['d'][-500:].mean(axis=0) - ic['d'])[1:] ** 2))
        self.assertLess(e1, 0.4 * e0)


class TestSAR(unittest.TestCase):
    def test_ideal_redundant_sar_resolution(self):
        s = m.SAR(m.sar_params(sigma_unit=0, a3=0, noise=0, cmp_noise=0))
        x, k = m.sine_test()
        enob, _ = m.enob_from_sine(s.convert(x) @ s.w_nom, k)
        self.assertGreater(enob, 10.3)
        self.assertAlmostEqual(s.w_nom.sum(), 1.0)

    def test_least_squares_recovers_true_weights(self):
        p = m.sar_params(a3=0, noise=1e-5, cmp_noise=0, ref_bits=24, ref_noise=0)
        s = m.SAR(p, seed=4)
        x = m.background_input(5000, seed=1)
        b = s.convert(x, seed=2)
        w = m.least_squares(m.features(b), s.reference(x))
        rel = np.linalg.norm(w[:-1] - s.w_true) / np.linalg.norm(s.w_true)
        rel0 = np.linalg.norm(s.w_nom - s.w_true) / np.linalg.norm(s.w_true)
        # residual is set by the unmodelled final SAR residue (quantization), not noise
        self.assertLess(rel, 0.15 * rel0)

    def test_lms_converges_toward_true_weights(self):
        p = m.sar_params(a3=0)
        s = m.SAR(p, seed=0)
        x = m.background_input(20000, seed=1)
        b = s.convert(x, seed=2)
        w, _ = m.nlms(m.features(b), s.reference(x), 0.03, w0=np.concatenate([s.w_nom, [0.0]]))
        rel = np.linalg.norm(w[:-1] - s.w_true) / np.linalg.norm(s.w_true)
        rel0 = np.linalg.norm(s.w_nom - s.w_true) / np.linalg.norm(s.w_true)
        self.assertLess(rel, 0.3 * rel0)


class TestMLP(unittest.TestCase):
    def test_gradient_check(self):
        rng = np.random.default_rng(0)
        net = m.MLP((3, 5, 4, 1), seed=1)
        X = rng.standard_normal((7, 3))
        y = rng.standard_normal(7)
        gW, gb, _ = net.grads(X, y)
        eps = 1e-6
        for li in range(len(net.W)):
            for (i, j) in ((0, 0), (net.W[li].shape[0] - 1, net.W[li].shape[1] - 1)):
                net.W[li][i, j] += eps
                lp = np.mean((net.forward(X) - y) ** 2)
                net.W[li][i, j] -= 2 * eps
                lm = np.mean((net.forward(X) - y) ** 2)
                net.W[li][i, j] += eps
                self.assertAlmostEqual(gW[li][i, j], (lp - lm) / (2 * eps), places=6)
            net.b[li][0] += eps
            lp = np.mean((net.forward(X) - y) ** 2)
            net.b[li][0] -= 2 * eps
            lm = np.mean((net.forward(X) - y) ** 2)
            net.b[li][0] += eps
            self.assertAlmostEqual(gb[li][0], (lp - lm) / (2 * eps), places=6)

    def test_fits_cubic(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, 4000)
        y = x - 0.3 * x ** 3
        net = m.MLP((1, 8, 8, 1), seed=0)
        net.train(x[:, None], y, steps=8000, lr=1e-2, batch=256)
        xt = np.linspace(-0.95, 0.95, 200)
        self.assertLess(np.sqrt(np.mean((net.forward(xt[:, None]) - (xt - 0.3 * xt ** 3)) ** 2)), 5e-3)   # < 1 % of signal rms

    def test_ops_table(self):
        ops = m.ops_table()
        self.assertEqual(ops['mlp_direct']['mac'], 12 * 64 + 64)
        self.assertEqual(ops['lms_linear']['mac'], 13)
        self.assertEqual(ops['lms_plus_mlp']['mac'], 8 + 64 + 8 + 13)


if __name__ == '__main__':
    unittest.main()
