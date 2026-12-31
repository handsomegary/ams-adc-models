"""Behavioral models of time-domain ADCs (numpy only).

Three converters:
  1. Open-loop ring-VCO ADC: input -> VCO frequency, the multi-phase ring phase is
     counted every sample, the first difference of the count is the output. The
     phase quantization error is first-order shaped by (1 - z^-1).
  2. Closed-loop VCO ADC: a continuous-time integrator in front of the VCO, the
     output fed back through an NRZ DAC. Loop gain suppresses the VCO
     nonlinearity in-band and adds one more order of shaping.
  3. TDC-based Nyquist ADC: sampled input -> voltage-to-time converter (VTC) ->
     delay-line TDC with per-stage mismatch, time noise and aperture jitter.

Units: input is normalized, full scale is [-1, 1]. All default numbers are
estimates (typical of recent work in ~28 nm), not measured values.
"""
from dataclasses import dataclass, field
import numpy as np


# ----------------------------------------------------------------------------
# spectrum helpers
# ----------------------------------------------------------------------------
def coherent_bin(fs, n, f_target):
    """Odd FFT bin closest to f_target (odd -> coprime with power-of-two n)."""
    k = int(round(f_target / fs * n))
    if k % 2 == 0:
        k += 1
    return max(k, 1)


def periodic_hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def _fold(b, n):
    b = b % n
    return n - b if b > n // 2 else b


def spectrum_metrics(y, fs, bw, k_sig, window="hann", n_harm=7):
    """SNDR/SNR/THD over [DC, bw] for a coherently sampled sine at bin k_sig."""
    y = np.asarray(y, float)
    n = len(y)
    y = y - y.mean()
    if window == "hann":
        w, sp = periodic_hann(n), 2
    else:
        w, sp = np.ones(n), 0
    Y = np.fft.rfft(y * w)
    P = np.abs(Y) ** 2
    nb = min(int(np.floor(bw / fs * n)), n // 2)
    inband = np.zeros(len(P), bool)
    inband[sp + 1:nb + 1] = True

    def bins_of(k):
        return [j for j in range(k - sp, k + sp + 1) if 0 <= j < len(P)]

    sig = bins_of(k_sig)
    p_sig = P[sig].sum()
    mask = inband.copy()
    mask[sig] = False
    p_nd = P[mask].sum()
    p_h = 0.0
    hd = {}
    for h in range(2, n_harm + 1):
        kb = _fold(h * k_sig, n)
        bb = [j for j in bins_of(kb) if mask[j]]
        ph = P[bb].sum() if bb else 0.0
        hd[h] = 10 * np.log10(ph / p_sig + 1e-300)
        p_h += ph
    p_n = max(p_nd - p_h, 1e-300)
    return dict(
        sndr=10 * np.log10(p_sig / p_nd),
        snr=10 * np.log10(p_sig / p_n),
        thd=10 * np.log10(p_h / p_sig + 1e-300),
        hd2=hd[2], hd3=hd[3],
        P=P, nb=nb,
    )


def enob(sndr_db):
    return (sndr_db - 1.76) / 6.02


# ----------------------------------------------------------------------------
# VCO-based ADC
# ----------------------------------------------------------------------------
@dataclass
class VCOParams:
    fs: float = 2.0e9          # sample rate (estimate, typical ring-VCO ADC)
    bw: float = 25e6           # signal bandwidth -> OSR = 40
    f0: float = 1.0e9          # VCO centre frequency
    kvco: float = 0.5e9        # Hz per unit of normalized input (+-1 -> +-500 MHz)
    n_phase: int = 16          # phases counted per VCO cycle (8-stage differential ring)
    a2: float = 0.0            # f = f0 + kvco*(v + a2 v^2 + a3 v^3); a2=0: pseudo-diff
    a3: float = 0.0            # cubic Kvco curvature (dK/K at full scale = 3*a3)
    pn_dbc: float = None       # VCO phase noise L(df) in dBc/Hz, None = noiseless
    pn_offset: float = 1e6     # offset where pn_dbc is quoted
    phase_mismatch: float = 0.0  # sigma of each phase tap position, in units of 1/n_phase
    k_loop: float = 1.0        # closed loop: integrator gain * Ts
    substeps: int = 8          # integration steps per sample
    seed: int = 1

    @property
    def osr(self):
        return self.fs / (2 * self.bw)

    @property
    def lsb(self):
        """Output LSB in normalized input units."""
        return 1.0 / (self.n_phase * self.kvco / self.fs)


def _vco_freq(p, v):
    return p.f0 + p.kvco * (v + p.a2 * v ** 2 + p.a3 * v ** 3)


def _phase_noise_sigma(p, dt):
    """Std of the VCO phase (cycles) accumulated in dt, white-FM (1/f^2) noise.

    L(df) = f0^2 c / df^2  ->  phase variance in cycles after dt = f0^2 c dt.
    """
    if p.pn_dbc is None:
        return 0.0
    c = 10 ** (p.pn_dbc / 10) * p.pn_offset ** 2 / p.f0 ** 2
    return p.f0 * np.sqrt(c * dt)


def _thresholds(p, rng):
    k = np.arange(p.n_phase)
    t = (k + p.phase_mismatch * rng.standard_normal(p.n_phase)) / p.n_phase
    t[0] = 0.0                     # reference tap
    return np.sort(np.clip(t, 0, 1 - 1e-12))


def _count(phase, thr):
    """Number of phase edges passed: whole cycles * n + taps passed in this cycle."""
    whole = np.floor(phase)
    frac = phase - whole
    return whole * len(thr) + np.searchsorted(thr, frac, side="right")


def sine_input(p, n, amp, f_target):
    k = coherent_bin(p.fs, n, f_target)
    return k, amp, k * p.fs / n


def vco_adc_open(p, n=2 ** 15, amp=0.9, f_target=None):
    """Open-loop VCO ADC. Returns (y in normalized input units, k_sig)."""
    rng = np.random.default_rng(p.seed)
    f_target = p.bw / 5 if f_target is None else f_target
    k, A, fin = sine_input(p, n, amp, f_target)
    s = p.substeps
    ts = 1 / p.fs
    dt = ts / s
    t_mid = (np.arange(n * s) + 0.5) * dt
    v = A * np.sin(2 * np.pi * fin * t_mid)
    dphi = _vco_freq(p, v) * dt
    sig = _phase_noise_sigma(p, dt)
    if sig > 0:
        dphi = dphi + sig * rng.standard_normal(dphi.shape)
    phase = np.concatenate([[0.0], np.cumsum(dphi)])[::s]  # phase at sample edges
    phase = phase + rng.uniform()                         # random initial phase
    thr = _thresholds(p, rng)
    cnt = _count(phase, thr)
    y_cnt = np.diff(cnt)
    y = (y_cnt * p.fs / p.n_phase - p.f0) / p.kvco
    return y, k


def vco_adc_closed(p, n=2 ** 15, amp=0.9, f_target=None, return_u=False):
    """First-order CT loop around the VCO quantizer.

    x - DAC -> integrator (gain k_loop/Ts) -> u -> VCO -> phase count -> y.
    The DAC is NRZ and switches at the sample edge (no excess loop delay).
    """
    rng = np.random.default_rng(p.seed)
    f_target = p.bw / 5 if f_target is None else f_target
    k, A, fin = sine_input(p, n, amp, f_target)
    s = p.substeps
    ts = 1 / p.fs
    dt = ts / s
    wi = p.k_loop / ts
    t_mid = (np.arange(n * s) + 0.5) * dt
    x = (A * np.sin(2 * np.pi * fin * t_mid)).reshape(n, s)
    # integral of x from the sample start to each substep midpoint, and over the sample
    xc = np.cumsum(x, axis=1) * dt
    x_mid = xc - 0.5 * x * dt
    x_tot = xc[:, -1]
    tm = (np.arange(s) + 0.5) * dt
    sig = _phase_noise_sigma(p, ts)
    noise = sig * rng.standard_normal(n) if sig > 0 else np.zeros(n)
    thr = _thresholds(p, rng)
    nph = p.n_phase
    phase = rng.uniform()
    cnt_prev = _count(np.array([phase]), thr)[0]
    u = 0.0
    vdac = 0.0
    y = np.empty(n)
    umax = 0.0
    for i in range(n):
        u_mid = u + wi * (x_mid[i] - vdac * tm)
        phase += float(np.sum(_vco_freq(p, u_mid))) * dt + noise[i]
        u = u + wi * (x_tot[i] - vdac * ts)
        whole = np.floor(phase)
        cnt = whole * nph + np.searchsorted(thr, phase - whole, side="right")
        yc = cnt - cnt_prev
        cnt_prev = cnt
        vdac = (yc * p.fs / nph - p.f0) / p.kvco
        y[i] = vdac
        umax = max(umax, abs(u))
    if return_u:
        return y, k, umax
    return y, k


# ---------------------------------------------------------------- theory
def sqnr_first_order(p, amp):
    """Linear model: LSB^2/12 white, shaped by (1-z^-1): in-band pi^2/(3 OSR^3)."""
    q = p.lsb ** 2 / 12 * np.pi ** 2 / (3 * p.osr ** 3)
    return 10 * np.log10(amp ** 2 / 2 / q)


def sqnr_second_order(p, amp):
    """Closed loop: NTF ~ (1-z^-1)^2 / k_loop in-band -> pi^4/(5 OSR^5)/k^2."""
    q = p.lsb ** 2 / 12 * np.pi ** 4 / (5 * p.osr ** 5) / p.k_loop ** 2
    return 10 * np.log10(amp ** 2 / 2 / q)


def snr_phase_noise(p, amp):
    """VCO phase noise appears unshaped (white) in the output y = d(phase)/n.

    Per-sample phase error sigma (cycles) -> output error sigma*fs/kvco, white,
    in-band fraction 1/OSR.
    """
    s = _phase_noise_sigma(p, 1 / p.fs) * p.fs / p.kvco
    return 10 * np.log10(amp ** 2 / 2 / (s ** 2 / p.osr))


def hd3_open_theory(p, amp):
    """v + a3 v^3 with v = A sin: third harmonic a3 A^3/4 vs fundamental A."""
    return 20 * np.log10(abs(p.a3) * amp ** 2 / 4 / (1 + 0.75 * p.a3 * amp ** 2))


# ----------------------------------------------------------------------------
# TDC-based Nyquist ADC
# ----------------------------------------------------------------------------
@dataclass
class TDCParams:
    fs: float = 500e6          # sample rate (estimate)
    n_bits: int = 8            # TDC resolution
    tau: float = 4e-12         # TDC LSB, interpolated/Vernier line in 28 nm (estimate)
    stage_sigma: float = 0.0   # per-stage delay mismatch, fraction of tau
    t_noise: float = 0.0       # rms time noise of VTC+TDC per conversion (s)
    ap_jitter: float = 0.0     # rms sampling-clock (aperture) jitter (s)
    vtc_c3: float = 0.0        # VTC cubic nonlinearity: t ~ (v + c3 v^3)
    seed: int = 2

    @property
    def tfs(self):
        return self.tau * 2 ** self.n_bits


def tdc_thresholds(p, rng):
    d = p.tau * (1 + p.stage_sigma * rng.standard_normal(2 ** p.n_bits - 1))
    return np.cumsum(d)  # 2^N - 1 thresholds


def tdc_adc(p, v, t_sample=None, dvdt=None):
    """Convert input samples v (normalized). dvdt, if given, models aperture jitter."""
    rng = np.random.default_rng(p.seed)
    thr = tdc_thresholds(p, rng)
    v = np.asarray(v, float)
    if p.ap_jitter > 0 and dvdt is not None:
        v = v + dvdt * p.ap_jitter * rng.standard_normal(v.shape)
    u = v + p.vtc_c3 * v ** 3
    t = p.tfs * (u + 1) / 2
    if p.t_noise > 0:
        t = t + p.t_noise * rng.standard_normal(t.shape)
    code = np.searchsorted(thr, t, side="right")
    return (code + 0.5) * 2 / 2 ** p.n_bits - 1, code


def tdc_sine(p, n=2 ** 14, amp=0.999, f_target=None):
    f_target = p.fs / 2 * 0.43 if f_target is None else f_target
    k = coherent_bin(p.fs, n, f_target)
    fin = k * p.fs / n
    t = np.arange(n) / p.fs
    v = amp * np.sin(2 * np.pi * fin * t)
    dvdt = amp * 2 * np.pi * fin * np.cos(2 * np.pi * fin * t)
    y, _ = tdc_adc(p, v, dvdt=dvdt)
    return y, k, fin


def code_density(p, n=2 ** 20):
    """Histogram test with a uniform input slightly beyond full scale."""
    rng = np.random.default_rng(p.seed + 100)
    v = rng.uniform(-1.02, 1.02, n)
    _, code = tdc_adc(p, v)
    h = np.bincount(code, minlength=2 ** p.n_bits).astype(float)
    h = h[1:-1]                          # drop the two end codes
    dnl = h / h.mean() - 1
    inl = np.cumsum(dnl)
    inl -= np.linspace(inl[0], inl[-1], len(inl))  # end-point fit
    return dnl, inl


def snr_time_noise(p, amp):
    """Time noise sigma_t referred to input: sigma_v = 2 sigma_t / Tfs."""
    sv = 2 * p.t_noise / p.tfs
    return 10 * np.log10(amp ** 2 / 2 / sv ** 2)


def snr_aperture(fin, sigma_j):
    return -20 * np.log10(2 * np.pi * fin * sigma_j)


def sndr_ideal(n_bits):
    return 6.02 * n_bits + 1.76
