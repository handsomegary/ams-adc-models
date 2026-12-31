"""Behavioral model of a two-stage pipelined-SAR ADC (numpy only).

  x -> [stage 1: coarse SAR, n1 bits, cap DAC] -> residue r = x - DAC(D1)
    -> (+ PN dither d, optional) -> residue amplifier, gain G (error, noise, cubic)
    -> [stage 2: fine SAR, n2 bits over the full scale] -> D2
  x_hat = DAC_nom(D1) + D2 / G_est - d

Redundancy: with redundancy=True the inter-stage gain is 2^(n1-1) instead of 2^n1,
so the ideal residue uses only half of the fine-stage range (1 bit overlap). The
other half absorbs coarse comparator offset/noise and the calibration dither.
Fine-stage bits are raised by one so the total resolution stays n1 + n2 - 1.

Calibration: background correlation (LMS) gain estimate with a 1-bit PN dither
injected into the residue.

Units: normalized input, full scale [-1, 1] (= +-1 V differential if FS is 2 Vppd).
All default numbers are estimates for a ~28 nm design, not measured values.
"""
from dataclasses import dataclass
import numpy as np


# ----------------------------------------------------------------------------
# spectrum helpers (same as the other topics)
# ----------------------------------------------------------------------------
def coherent_bin(fs, n, f_target):
    k = int(round(f_target / fs * n))
    if k % 2 == 0:
        k += 1
    return max(k, 1)


def _fold(b, n):
    b = b % n
    return n - b if b > n // 2 else b


def spectrum_metrics(y, fs, k_sig, n_harm=7):
    """Nyquist ADC metrics, rectangular window, coherent sine at bin k_sig."""
    y = np.asarray(y, float)
    n = len(y)
    P = np.abs(np.fft.rfft(y - y.mean())) ** 2
    P[0] = 0.0
    p_sig = P[k_sig]
    p_nd = P.sum() - p_sig
    p_h = 0.0
    hd = {}
    for h in range(2, n_harm + 1):
        kb = _fold(h * k_sig, n)
        ph = P[kb] if kb != k_sig and kb != 0 else 0.0
        hd[h] = 10 * np.log10(ph / p_sig + 1e-300)
        p_h += ph
    p_n = max(p_nd - p_h, 1e-300)
    return dict(sndr=10 * np.log10(p_sig / p_nd), snr=10 * np.log10(p_sig / p_n),
                sfdr=10 * np.log10(p_sig / np.max(np.delete(P, k_sig))),
                thd=10 * np.log10(p_h / p_sig + 1e-300), hd3=hd[3], P=P)


def enob(s):
    return (s - 1.76) / 6.02


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
@dataclass
class PipSARParams:
    fs: float = 250e6        # sample rate (estimate, typical 12-b Pip-SAR)
    n1: int = 6              # coarse SAR bits
    n2: int = 7              # fine SAR bits (with redundancy); 12 bits total
    redundancy: bool = True  # gain 2^(n1-1) + one extra fine bit; else gain 2^n1, n2-1 bits
    gain_err: float = 0.0    # relative RA gain error (G_actual = G_nom (1 + gain_err))
    ra_a3: float = 0.0       # RA output compression: z = u - ra_a3 u^3 (u in fine FS units)
    ra_noise: float = 0.0    # RA noise, input-referred, rms (normalized units)
    samp_noise: float = 0.0  # stage-1 sampling kT/C noise, rms (normalized units)
    cmp1_offset: float = 0.0  # coarse comparator offset, in coarse LSBs
    cmp1_noise: float = 0.0   # coarse comparator noise rms, in coarse LSBs
    cmp2_offset: float = 0.0  # fine comparator offset, in fine LSBs
    dac1_mismatch: float = 0.0  # coarse DAC unit-capacitor sigma (relative)
    dither: bool = False     # inject +-dither_lsb1 coarse LSB PN dither into the residue
    dither_lsb1: float = 0.25
    seed: int = 3

    @property
    def gain(self):
        return 2.0 ** (self.n1 - 1) if self.redundancy else 2.0 ** self.n1

    @property
    def n2_eff(self):
        return self.n2 if self.redundancy else self.n2 - 1

    @property
    def n_total(self):
        return self.n1 + self.n2_eff - (1 if self.redundancy else 0)

    @property
    def lsb1(self):
        return 2.0 / 2 ** self.n1

    @property
    def lsb2(self):
        return 2.0 / 2 ** self.n2_eff


def _dac1_weights(p, rng):
    """Actual coarse-DAC bit weights (normalized), unit caps with sigma dac1_mismatch."""
    w = []
    for i in range(p.n1):
        nu = 2 ** (p.n1 - 1 - i)
        err = p.dac1_mismatch * np.sqrt(nu) * rng.standard_normal() if p.dac1_mismatch else 0.0
        w.append((nu + err) * p.lsb1)
    return np.array(w)


def convert(p, x, rng=None):
    """Run the analog chain on samples x. Returns a dict of raw stage outputs."""
    rng = np.random.default_rng(p.seed) if rng is None else rng
    n = len(x)
    w_act = _dac1_weights(p, rng)
    xs = x + (p.samp_noise * rng.standard_normal(n) if p.samp_noise else 0.0)
    # coarse SAR (binary search, DAC levels from actual weights)
    bits = np.zeros((n, p.n1), dtype=np.int8)
    level = np.full(n, -1.0)                    # DAC bottom
    os1 = p.cmp1_offset * p.lsb1
    for i in range(p.n1):
        trial = level + w_act[i]
        nz = p.cmp1_noise * p.lsb1 * rng.standard_normal(n) if p.cmp1_noise else 0.0
        b = (xs - trial + os1 + nz) > 0
        bits[:, i] = b
        level = np.where(b, trial, level)
    code1 = bits.astype(int) @ (2 ** np.arange(p.n1 - 1, -1, -1))
    resid = xs - (level + 0.5 * p.lsb1)        # half-LSB shift (ideal cap)
    pn = rng.choice([-1.0, 1.0], n) if p.dither else np.zeros(n)
    d = pn * p.dither_lsb1 * p.lsb1
    r_in = resid + d + (p.ra_noise * rng.standard_normal(n) if p.ra_noise else 0.0)
    u = p.gain * (1 + p.gain_err) * r_in
    z = u - p.ra_a3 * u ** 3
    # fine SAR: ideal n2_eff-bit quantizer over [-1, 1] with offset, clipped
    q = np.floor((z + 1 + p.cmp2_offset * p.lsb2) / p.lsb2)
    over = (q < 0) | (q > 2 ** p.n2_eff - 1)
    code2 = np.clip(q, 0, 2 ** p.n2_eff - 1)
    z_hat = -1 + (code2 + 0.5) * p.lsb2
    return dict(code1=code1, z_hat=z_hat, pn=pn, d=d, over=over, resid=resid)


def reconstruct(p, raw, g_est=None):
    g = p.gain if g_est is None else g_est
    coarse = -1 + (raw["code1"] + 0.5) * p.lsb1
    return coarse + raw["z_hat"] / g - raw["d"]


def lms_gain_cal(p, raw, schedule=((2 ** 16, 2 ** -10), (2 ** 18, 2 ** -14), (None, 2 ** -18)),
                 g0=None):
    """Background correlation gain estimate: g <- g + mu (z*pn/d_amp - g).

    E[z * pn] = G_actual * d_amp because the residue is uncorrelated with the PN
    sequence. mu is gear-shifted (large first, then small). Returns g track.
    """
    if not p.dither:
        raise ValueError("correlation calibration needs the PN dither")
    damp = p.dither_lsb1 * p.lsb1
    s = raw["z_hat"] * raw["pn"] / damp
    g = p.gain if g0 is None else g0
    track = np.empty(len(s))
    i = 0
    for (n_end, mu) in schedule:
        n_end = len(s) if n_end is None else min(n_end, len(s))
        a = 1 - mu
        for j in range(i, n_end):
            g = a * g + mu * s[j]
            track[j] = g
        i = n_end
    return track


def sine(p, n, amp=0.995, f_target=None, n_total=None):
    """Coherent sine over the last n samples of n_total (default n_total = n)."""
    f_target = 0.43 * p.fs / 2 if f_target is None else f_target
    k = coherent_bin(p.fs, n, f_target)
    m = n if n_total is None else n_total
    t = np.arange(m)
    return amp * np.sin(2 * np.pi * k * t / n + 0.1), k


def run(p, n=2 ** 14, amp=0.995, cal=False, n_cal=2 ** 20, f_target=None):
    """One measurement. cal=True runs LMS on n_cal samples, then measures the last n."""
    if cal:
        x, k = sine(p, n, amp, f_target, n_total=n_cal)
        raw = convert(p, x)
        track = lms_gain_cal(p, raw)
        g = track[-1]
        sl = slice(n_cal - n, n_cal)
        raw_m = {key: v[sl] for key, v in raw.items()}
        y = reconstruct(p, raw_m, g)
        r = spectrum_metrics(y, p.fs, k)
        r.update(g_est=g, track=track, over_frac=raw["over"].mean())
        return r
    x, k = sine(p, n, amp, f_target)
    raw = convert(p, x)
    y = reconstruct(p, raw)
    r = spectrum_metrics(y, p.fs, k)
    r.update(g_est=p.gain, over_frac=raw["over"].mean(), y=y)
    return r


# --------------------------------------------------------------- theory
def sndr_ideal(n_bits):
    return 6.02 * n_bits + 1.76


def snr_with_noise(p, amp, sigma):
    """Quantization (LSB^2/12) plus white input-referred noise sigma."""
    lsb = 2.0 / 2 ** p.n_total
    return 10 * np.log10(amp ** 2 / 2 / (lsb ** 2 / 12 + sigma ** 2))


def sndr_gain_error(p, amp, eps):
    """Uncalibrated gain error: error = eps * residue (+ dither), residue ~ uniform.

    Residue ~ U(-lsb1/2, lsb1/2) -> error rms = eps * lsb1 / sqrt(12) (plus the
    dither +-d_amp if present), added to the 12-bit quantization noise.
    Valid while the fine stage does not clip.
    """
    lsb = 2.0 / 2 ** p.n_total
    var = (eps / (1 + eps)) ** 2 * (p.lsb1 ** 2 / 12 + (p.dither_lsb1 * p.lsb1) ** 2 * p.dither)
    return 10 * np.log10(amp ** 2 / 2 / (lsb ** 2 / 12 + var))
