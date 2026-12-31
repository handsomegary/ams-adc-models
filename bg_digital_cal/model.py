"""Background digital calibration of analog non-idealities: LMS and a small MLP.

Part A -- time-interleaved ADC (TI-ADC), M channels with offset, gain and
sampling-time skew.  Fully *blind* background calibration (no test signal),
block LMS, all relative to channel 0:
  offset : o_m <- o_m + mu_o * mean(y_m - o_m)            (input assumed zero-mean)
  gain   : c_m <- c_m * (1 + mu_g * (P_0 - P_m)/P_0)       (equal channel power)
  skew   : d_m <- d_m - mu_s * Ts * (C_{m-1,m} - C_{m,m+1}) / P
           correction y_c = z - d_m * (h_diff * z)          (first-order Taylor)
  where C_{a,b} is the correlation of adjacent corrected samples.  For a
  low-pass input the autocorrelation falls with lag, so equal adjacent
  correlations means equal sampling intervals.

Part B -- SAR ADC with capacitor mismatch and a front-end nonlinearity.
Sub-radix-2 (redundant) SAR so that digital weights can fix the mismatch.
A slow, accurate reference ADC samples a subset of the same input
("reference-channel" background calibration) and provides targets for:
  * LMS (NLMS) on the bit weights (linear in bits),
  * least squares with odd/even polynomial terms (what LMS with those
    features would converge to),
  * a numpy MLP (tanh hidden layers, Adam) on the raw bits ("direct"),
  * a hybrid: LMS output -> tiny MLP that learns the residual.
Operation counts per corrected sample are given as a hardware-cost proxy.

All default numbers are typical *estimates*, not measured data.
"""
import math

import numpy as np

# ===================================================== Part A: TI-ADC ====

TI_DEFAULTS = dict(
    fs=4e9, M=4, bits=12,
    offset_sigma=5e-3,    # fraction of FS (1.0), estimate
    gain_sigma=0.01,      # relative, estimate
    skew_sigma=1e-12,     # s, estimate
    noise_sigma=1e-4,     # input-referred thermal noise (FS units), estimate
    n_tones=120,
    f_lo=0.02, f_hi=0.42,  # input band (fraction of fs); skew cal needs < 0.5 fs
    rms=0.25,             # input rms (FS units) -> ~ -9 dBFS
)


def ti_params(**kw):
    p = dict(TI_DEFAULTS)
    for k in kw:
        if k not in p:
            raise KeyError(k)
    p.update(kw)
    return p


class MultiTone:
    """Band-limited 'busy' input, evaluable at arbitrary times."""

    def __init__(self, p, seed=0):
        rng = np.random.default_rng(seed)
        fs = p['fs']
        f = rng.uniform(p['f_lo'], p['f_hi'], 4 * p['n_tones'])
        # blind TI calibration assumes no strong input at k*fs/M (it aliases to
        # DC in each channel): keep tones away from those frequencies
        km = np.round(f * p['M']) / p['M']
        f = f[np.abs(f - km) > 0.01][:p['n_tones']]
        self.f = f * fs
        self.ph = rng.uniform(0, 2 * np.pi, p['n_tones'])
        self.a = np.full(p['n_tones'], p['rms'] * math.sqrt(2.0 / p['n_tones']))

    def __call__(self, t):
        out = np.zeros_like(t)
        for a, f, ph in zip(self.a, self.f, self.ph):
            out += a * np.sin(2 * np.pi * f * t + ph)
        return out


class BandNoise:
    """Periodic band-limited Gaussian noise over an n-sample record.

    Exact evaluation at t = n Ts + tau for any constant tau via a phase ramp in
    the frequency domain (the record is one period).  Bins within +-1 % of
    k fs/M are left empty (blind TI calibration assumes no strong input there).
    """

    def __init__(self, p, n, seed=0):
        rng = np.random.default_rng(seed)
        self.n, self.fs = n, p['fs']
        f = np.fft.rfftfreq(n)                      # cycles/sample
        band = (f >= p['f_lo']) & (f <= p['f_hi'])
        km = np.round(f * p['M']) / p['M']
        band &= np.abs(f - km) > 0.01
        X = np.zeros(len(f), complex)
        X[band] = rng.standard_normal(band.sum()) + 1j * rng.standard_normal(band.sum())
        x = np.fft.irfft(X, n)
        X *= p['rms'] / np.std(x)
        self.X, self.f = X, f

    def at_offset(self, tau):
        """x(k Ts + tau) for k = 0..n-1."""
        return np.fft.irfft(self.X * np.exp(2j * np.pi * self.f * tau * self.fs), self.n)


def ti_draw_mismatch(p, seed=0):
    rng = np.random.default_rng(seed)
    M = p['M']
    return dict(offset=p['offset_sigma'] * rng.standard_normal(M),
                gain=1 + p['gain_sigma'] * rng.standard_normal(M),
                skew=p['skew_sigma'] * rng.standard_normal(M))


def quantize(x, bits):
    lsb = 2.0 / 2 ** bits
    return np.clip(np.round(x / lsb - 0.5) + 0.5, -2 ** (bits - 1) + 0.5, 2 ** (bits - 1) - 0.5) * lsb


def ti_adc_samples(p, mis, n, sig, seed=1):
    """Raw TI-ADC output and the ideal reference g_0 * x(n Ts + skew_0).

    sig: BandNoise (exact skew via phase ramp) or a callable x(t).
    """
    rng = np.random.default_rng(seed)
    Ts = 1 / p['fs']
    nn = np.arange(n)
    m = nn % p['M']
    if isinstance(sig, BandNoise):
        x = np.empty(n)
        for q in range(p['M']):
            xq = sig.at_offset(mis['skew'][q])
            x[m == q] = xq[m == q]
        x0 = sig.at_offset(mis['skew'][0])
    else:
        x = sig(nn * Ts + mis['skew'][m])
        x0 = sig(nn * Ts + mis['skew'][0])
    y = mis['gain'][m] * (x + p['noise_sigma'] * rng.standard_normal(n)) + mis['offset'][m]
    y = quantize(y, p['bits'])
    ref = mis['gain'][0] * x0
    return y, ref


def diff_fir(L=20, beta=6.0):
    """Windowed ideal differentiator (per sample period): h[k] = (-1)^k / k."""
    k = np.arange(-L, L + 1)
    h = np.zeros(2 * L + 1)
    nz = k != 0
    h[nz] = np.cos(np.pi * k[nz]) / k[nz]
    return h * np.kaiser(2 * L + 1, beta)


def ti_calibrate(y, p, block=256, mu_o=4e-3, mu_g=1e-3, mu_s=2e-3, ref=None,
                 enable=('offset', 'gain', 'skew'), L=20):
    """Blind block-LMS background calibration.

    Returns corrected output, coefficient trajectories and (if ref given) the
    SNDR of each block versus the ideal reference.
    """
    M = p['M']
    Ts = 1 / p['fs']
    h = diff_fir(L)
    n = len(y)
    B = block * M
    nb = (n - 2 * L) // B
    o = np.zeros(M)
    c = np.ones(M)
    d = np.zeros(M)
    yc_all = np.zeros(n)
    hist = dict(o=np.zeros((nb, M)), c=np.zeros((nb, M)), d=np.zeros((nb, M)), sndr=np.zeros(nb))
    lane_ext = np.arange(-L, B + L) % M
    for b in range(nb):
        s0 = L + b * B
        seg = y[s0 - L:s0 + B + L]
        z = c[lane_ext] * (seg - o[lane_ext])
        if 'skew' in enable:
            dz = np.convolve(z, h, mode='same')             # Ts * dz/dt
            yc = z - (d[lane_ext] / Ts) * dz
        else:
            yc = z
        core = yc[L:L + B].reshape(block, M)
        raw = seg[L:L + B].reshape(block, M)
        zc = z[L:L + B].reshape(block, M)
        yc_all[s0:s0 + B] = core.ravel()
        # ---- updates
        if 'offset' in enable:
            o += mu_o * (raw.mean(axis=0) - o)
        pw = np.mean(zc ** 2, axis=0)
        if b == 0:
            pch = pw.copy()
        pch = 0.98 * pch + 0.02 * pw                    # slow per-channel power trackers
        pbar = pch.mean()
        if 'gain' in enable:
            # normalise by the long-term power (a per-block ratio would be biased)
            c[1:] *= 1 + mu_g * (pw[0] - pw[1:]) / pbar
        if 'skew' in enable:
            ext = yc[L:L + B + 1]                         # one extra sample (next block ch0)
            prod = ext[:-1] * ext[1:]                      # C(m, m+1) at index of m
            Cm = prod.reshape(block, M).mean(axis=0)
            Cm = Cm / np.sqrt(pch * np.roll(pch, -1))      # correlation coefficient: gain-insensitive
            e = np.roll(Cm, 1) - Cm                        # rho(m-1,m) - rho(m,m+1)
            d[1:] -= mu_s * Ts * e[1:]
        hist['o'][b], hist['c'][b], hist['d'][b] = o, c, d
        if ref is not None:
            r = ref[s0:s0 + B]
            hist['sndr'][b] = 10 * np.log10(np.mean(r ** 2) / np.mean((core.ravel() - r) ** 2))
    return yc_all, hist, nb * B + 2 * L


def ideal_corrections(mis):
    """Converged values the blind loop should reach (relative to channel 0)."""
    return dict(o=mis['offset'], c=mis['gain'][0] / mis['gain'], d=mis['skew'] - mis['skew'][0])


def lms_offset_trajectory(y, mu):
    """Per-sample LMS o_n = o_{n-1} + mu (y_n - o_{n-1}) (for the misadjustment test)."""
    o = np.empty(len(y))
    acc = 0.0
    for i, v in enumerate(y):
        acc += mu * (v - acc)
        o[i] = acc
    return o


def sndr_db(sig, err):
    return 10 * np.log10(np.mean(sig ** 2) / np.mean(err ** 2))


# =================================================== Part B: SAR ADC ====

SAR_DEFAULTS = dict(
    n_steps=12,
    radix=1.8,          # sub-radix-2 redundancy (estimate)
    sigma_unit=0.15,    # relative mismatch of the smallest cap (estimate, ~0.1 fF unit)
    a2=0.0,             # front-end nonlinearity x + a2 x^2 + a3 x^3
    a3=-0.005,          # ~ -59 dBc HD3 at 0.95 FS (estimate, e.g. sampling switch)
    noise=1.5e-4,       # input-referred thermal noise rms (FS units), estimate
    cmp_noise=1e-4,     # comparator noise rms (FS units), estimate
    ref_bits=14,        # reference ADC resolution
    ref_noise=5e-5,     # reference ADC noise rms
)


def sar_params(**kw):
    p = dict(SAR_DEFAULTS)
    for k in kw:
        if k not in p:
            raise KeyError(k)
    p.update(kw)
    return p


class SAR:
    def __init__(self, p=None, seed=0):
        self.p = sar_params() if p is None else p
        p = self.p
        n = p['n_steps']
        w = p['radix'] ** np.arange(n - 1, -1, -1, dtype=float)
        self.w_nom = w / w.sum()                     # nominal digital weights, sum = 1
        units = self.w_nom / self.w_nom[-1]          # in units of the smallest cap
        rng = np.random.default_rng(seed)
        self.w_true = self.w_nom * (1 + p['sigma_unit'] / np.sqrt(units) * rng.standard_normal(n))

    def convert(self, x, seed=0):
        """Return bit matrix (len(x) x n_steps) with values +-1."""
        p = self.p
        rng = np.random.default_rng(seed)
        v = x + p['a2'] * x ** 2 + p['a3'] * x ** 3 + p['noise'] * rng.standard_normal(len(x))
        bits = np.empty((len(x), p['n_steps']))
        for i in range(p['n_steps']):
            b = np.where(v + p['cmp_noise'] * rng.standard_normal(len(x)) >= 0, 1.0, -1.0)
            bits[:, i] = b
            v = v - b * self.w_true[i]
        return bits

    def reference(self, x, seed=0):
        p = self.p
        rng = np.random.default_rng(seed + 7)
        return quantize(x + p['ref_noise'] * rng.standard_normal(len(x)), p['ref_bits'])


def background_input(n, seed=0):
    """Training input: band-limited-like random amplitudes over most of the range."""
    rng = np.random.default_rng(seed)
    # mixture: uniform covers the full range evenly
    return rng.uniform(-0.98, 0.98, n)


def sine_test(nfft=4096, cycles=401, amp=0.95):
    return amp * np.sin(2 * np.pi * cycles * np.arange(nfft) / nfft), cycles


def enob_from_sine(y, k):
    Y = np.fft.rfft(y * 1.0)
    pw = np.abs(Y) ** 2
    ps = pw[k]
    pn = pw[1:].sum() - ps
    sndr = 10 * np.log10(ps / pn)
    return (sndr - 1.76) / 6.02, sndr


# ---- linear-in-parameters calibrators

def features(bits, kind='linear', w_nom=None):
    one = np.ones((bits.shape[0], 1))
    if kind == 'linear':
        return np.hstack([bits, one])
    yn = bits @ w_nom
    return np.hstack([bits, one, yn[:, None] ** 2, yn[:, None] ** 3])


def nlms(F, target, mu, w0=None, track=None):
    """Normalized LMS, one pass.  Returns final weights and optional error trace."""
    w = np.zeros(F.shape[1]) if w0 is None else w0.copy()
    nf = np.einsum('ij,ij->i', F, F)
    errs = [] if track is not None else None
    for i in range(F.shape[0]):
        e = target[i] - F[i] @ w
        w += mu * e * F[i] / nf[i]
        if track is not None and i % track == 0:
            errs.append((i, w.copy()))
    return w, errs


def least_squares(F, target, ridge=1e-9):
    A = F.T @ F + ridge * np.eye(F.shape[1])
    return np.linalg.solve(A, F.T @ target)


# ---- MLP in numpy

class MLP:
    """Fully connected tanh MLP with linear output, trained with Adam on MSE."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.standard_normal((a, b)) * math.sqrt(1.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.sizes = sizes

    def forward(self, X, keep=False):
        acts = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.tanh(h)
            acts.append(h)
        return (h[:, 0], acts) if keep else h[:, 0]

    def grads(self, X, y):
        out, acts = self.forward(X, keep=True)
        n = X.shape[0]
        delta = (2.0 / n) * (out - y)[:, None]
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = acts[i].T @ delta
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (1 - acts[i] ** 2)
        return gW, gb, float(np.mean((out - y) ** 2))

    def params(self):
        return self.W + self.b

    def train(self, X, y, steps=4000, batch=256, lr=3e-3, lr_end=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        ps = self.params()
        mo = [np.zeros_like(q) for q in ps]
        ve = [np.zeros_like(q) for q in ps]
        b1, b2, eps = 0.9, 0.999, 1e-8
        n = X.shape[0]
        hist = []
        for t in range(1, steps + 1):
            idx = rng.integers(0, n, min(batch, n))
            gW, gb, loss = self.grads(X[idx], y[idx])
            g = gW + gb
            a = lr * (lr_end / lr) ** (t / steps)          # exponential decay
            for q, gq, mq, vq in zip(ps, g, mo, ve):
                mq *= b1
                mq += (1 - b1) * gq
                vq *= b2
                vq += (1 - b2) * gq * gq
                mh = mq / (1 - b1 ** t)
                vh = vq / (1 - b2 ** t)
                q -= a * mh / (np.sqrt(vh) + eps)
            if t % 200 == 0:
                hist.append(loss)
        return hist

    def ops(self):
        """(multiply-accumulates, activations) per inference."""
        mac = sum(a * b for a, b in zip(self.sizes[:-1], self.sizes[1:]))
        act = sum(self.sizes[1:-1])
        return mac, act


def ops_table(n_bits=12, hidden=(64,), hybrid_hidden=(8, 8)):
    lin = dict(mac=n_bits + 1, act=0)
    poly = dict(mac=n_bits + 1 + 2 + 2, act=0)        # + square, cube, 2 extra MAC
    s = (n_bits,) + tuple(hidden) + (1,)
    mac = sum(a * b for a, b in zip(s[:-1], s[1:]))
    direct = dict(mac=mac, act=sum(hidden))
    s2 = (1,) + tuple(hybrid_hidden) + (1,)
    mac2 = sum(a * b for a, b in zip(s2[:-1], s2[1:])) + n_bits + 1
    hyb = dict(mac=mac2, act=sum(hybrid_hidden))
    return dict(lms_linear=lin, lms_poly=poly, mlp_direct=direct, lms_plus_mlp=hyb)


class Calibrators:
    """Fit all calibrators on (bits, target) and apply them."""

    def __init__(self, sar):
        self.sar = sar

    def fit(self, bits, target, mlp_steps=10000, hidden=(64,), hybrid_hidden=(8, 8), seed=0,
            lms_mu=0.05, lms_passes=1, which=('lms', 'ls_lin', 'ls_poly', 'mlp', 'hybrid')):
        wn = self.sar.w_nom
        self.models = {}
        if 'lms' in which:
            F = features(bits, 'linear')
            w = np.concatenate([wn, [0.0]])
            for _ in range(lms_passes):
                w, _ = nlms(F, target, lms_mu, w0=w)
            self.models['lms'] = w
        if 'ls_lin' in which or 'hybrid' in which:
            self.models['ls_lin'] = least_squares(features(bits, 'linear'), target)
        if 'ls_poly' in which:
            self.models['ls_poly'] = least_squares(features(bits, 'poly', wn), target)
        if 'mlp' in which:
            net = MLP((bits.shape[1],) + tuple(hidden) + (1,), seed=seed)
            net.train(bits, target, steps=mlp_steps, seed=seed, lr=1e-2, batch=512)
            self.models['mlp'] = net
        if 'hybrid' in which:
            # LMS front end (use LS = converged LMS) + small MLP on the residual
            lin = features(bits, 'linear') @ self.models['ls_lin']
            res = target - lin
            sc = max(np.std(res), 1e-12)
            net = MLP((1,) + tuple(hybrid_hidden) + (1,), seed=seed)
            net.train(lin[:, None], res / sc, steps=mlp_steps, seed=seed, lr=1e-2, batch=512)
            self.models['hybrid'] = (net, sc)
        return self

    def apply(self, bits, name):
        wn = self.sar.w_nom
        mdl = self.models[name]
        if name in ('lms', 'ls_lin'):
            return features(bits, 'linear') @ mdl
        if name == 'ls_poly':
            return features(bits, 'poly', wn) @ mdl
        if name == 'mlp':
            return mdl.forward(bits)
        if name == 'hybrid':
            net, sc = mdl
            lin = features(bits, 'linear') @ self.models['ls_lin']
            return lin + sc * net.forward(lin[:, None])
        raise KeyError(name)
