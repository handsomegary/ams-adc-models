"""Behavioral model: loop-unrolled async SAR slice, time-interleaved (TI) array,
and an ADC-based 56 GBd PAM4 link (channel -> TI-ADC -> FFE/DFE -> slicer).

Pure numpy. Every default parameter value below is an ESTIMATE for a 28 nm
design (from typical published numbers / hand estimates), NOT a measured or
PDK-extracted value. Each is marked "[assumption]".

Units: volts, seconds, hertz. Differential signals throughout.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

K_BOLTZ = 1.380649e-23
T_KELVIN = 300.0


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
_erfc_vec = np.vectorize(math.erfc, otypes=[float])


def qfunc(x):
    """Gaussian tail Q(x) = 0.5*erfc(x/sqrt(2)) (no scipy)."""
    return 0.5 * _erfc_vec(np.asarray(x, dtype=float) / math.sqrt(2.0))


def pam4_ser_from_snr(snr_lin):
    """PAM4 symbol error rate for levels {-3,-1,1,3} with Gaussian error.

    Decision distance d = 1 (half of the level spacing 2), error std sigma.
    SNR is defined at the slicer as E[a^2]/sigma^2 = 5/sigma^2, so
        SER = 2*(1 - 1/4) * Q(d/sigma) = 1.5 * Q(sqrt(SNR/5)).
    """
    return 1.5 * qfunc(np.sqrt(np.asarray(snr_lin, dtype=float) / 5.0))


def pam4_ber_from_snr(snr_lin):
    """Gray-coded PAM4: one bit error per (nearest-neighbour) symbol error,
    2 bits per symbol -> BER = SER/2 = 0.75*Q(sqrt(SNR/5))."""
    return 0.5 * pam4_ser_from_snr(snr_lin)


def fftconvolve(a, b):
    """Linear convolution via numpy FFT (scipy is not available)."""
    n = len(a) + len(b) - 1
    nfft = 1 << (n - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(a, nfft) * np.fft.rfft(b, nfft), nfft)
    return out[:n]


def sndr_from_samples(x, signal_bin):
    """Coherent (unwindowed) FFT SNDR. DC bin excluded; everything else that is
    not the signal bin (noise, harmonics, interleaving spurs) counts as N+D."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    spec = np.abs(np.fft.rfft(x)) ** 2
    spec[0] = 0.0
    if n % 2 == 0:
        spec[-1] *= 0.5  # Nyquist bin counted once
    p_sig = spec[signal_bin]
    p_nd = spec.sum() - p_sig
    return 10.0 * np.log10(p_sig / max(p_nd, 1e-300))


def enob_from_sndr(sndr_db):
    return (sndr_db - 1.76) / 6.02


# ----------------------------------------------------------------------------
# single SAR slice
# ----------------------------------------------------------------------------
@dataclass
class SliceParams:
    nbits: int = 6
    vfs: float = 0.6            # differential full scale, V peak-to-peak  [assumption]
    dac_unit_sigma: float = 0.01  # relative sigma of one unit cap (~0.5 fF MOM) [assumption]
    comp_offset_sigma: float = 2e-3  # per-comparator input offset, V rms, residual
    #   after a coarse one-time trim. Raw 28 nm StrongARM offset is ~5-15 mV.  [assumption]
    comp_noise_sigma: float = 1.0e-3  # comparator input-referred noise, V rms [assumption]
    c_sample: float = 50e-15    # sampling cap per side, F -> kT/C noise       [assumption]
    tau: float = 8e-12          # comparator regeneration time constant        [assumption]
    t_bit: float = 60e-12       # fixed per-bit delay: comparator at large input
    #   + ready detect + DAC switching/settling + logic                         [assumption]
    v_sat: float = 0.1          # |input| above which the comparator decides in
    #   t_bit (no extra regeneration time)                                       [assumption]
    conv_frac: float = 0.6      # fraction of the slice period available for conversion [assumption]
    t_overhead: float = 50e-12  # reset / sampling-edge overhead inside that window [assumption]
    meta_mode: str = "zeros"    # what happens to unresolved bits (see sar_convert)
    quantize: bool = True       # False -> ideal analog pass-through (for tests/budget)

    @property
    def lsb(self):
        return self.vfs / 2 ** self.nbits

    @property
    def ktc_sigma(self):
        # differential: two sides, each kT/C
        return math.sqrt(2.0 * K_BOLTZ * T_KELVIN / self.c_sample) if self.c_sample else 0.0

    def t_avail(self, fs_slice):
        return self.conv_frac / fs_slice - self.t_overhead


def draw_slice_die(p: SliceParams, rng, m: int = 1):
    """Random static (per-die) quantities for m slices.

    Returns dict with
      weights (m, N): actual DAC bit weights in volts, MSB first;
      comp_os (m, N): per-comparator offsets (loop-unrolled: one comparator per bit).
    Binary cap array: bit i (MSB i=0) has 2^(N-1-i) units, plus one dummy unit.
    Each unit cap has relative sigma dac_unit_sigma; weight_i = Vfs*C_i/C_total.
    """
    n = p.nbits
    units = 2.0 ** np.arange(n - 1, -1, -1)
    c = units[None, :] * (1.0 + p.dac_unit_sigma / np.sqrt(units)[None, :]
                          * rng.standard_normal((m, n)))
    c_dummy = 1.0 + p.dac_unit_sigma * rng.standard_normal((m, 1))
    ctot = c.sum(axis=1, keepdims=True) + c_dummy
    weights = p.vfs * c / ctot
    comp_os = p.comp_offset_sigma * rng.standard_normal((m, n))
    return {"weights": weights, "comp_os": comp_os}


def sar_convert(vin, p: SliceParams, weights, comp_os, rng, t_avail, return_info=False):
    """Vectorised loop-unrolled asynchronous SAR conversion.

    vin      : (S,) sampled differential input (noise already added by caller)
    weights  : (S, N) or (N,) actual DAC weights (V), MSB first
    comp_os  : (S, N) or (N,) per-comparator offsets (V)
    t_avail  : conversion time available (s)

    Comparator k sees v = vin - threshold_k + offset_k + noise (fresh noise per
    decision). Decision time is
        t_k = t_bit + tau * max(0, ln(v_sat/|v|))
    (the task's t = tau*ln(Vscale/|v|) with Vscale = v_sat, floored at t_bit).
    Times accumulate over the bits. If the cumulative time passes t_avail
    during bit k, bit k and all later bits are not resolved and are FORCED:
      meta_mode="zeros"   : bits k..N-1 = 0 (comparator outputs stay at reset;
                            physical default for a loop-unrolled SAR with no
                            metastability detector). Error up to 2^(N-1-k) LSB.
      meta_mode="midcode" : bit k = 1, later bits 0. Output then sits at the
                            threshold being tested, so the error is |v_k|+0.5 LSB
                            at most, where v_k is that bit's residue: usually
                            small (a slow decision means small |v|), but not
                            always, because time can also run out on a fast
                            decision after slow earlier ones
                            (models a metastability detector; cheap fix).
    Output is reconstructed with IDEAL binary weights (no digital calibration).
    """
    n = p.nbits
    s = vin.shape[0]
    vfs = p.vfs
    w = np.broadcast_to(weights, (s, n)) if weights.ndim == 1 else weights
    os_ = np.broadcast_to(comp_os, (s, n)) if comp_os.ndim == 1 else comp_os
    prefix = np.zeros(s)
    code = np.zeros(s, dtype=np.int64)
    t_cum = np.zeros(s)
    alive = np.ones(s, dtype=bool)
    timeout_bit = np.full(s, -1, dtype=np.int16)
    for k in range(n):
        thr = -0.5 * vfs + prefix + w[:, k]
        v = vin - thr + os_[:, k]
        if p.comp_noise_sigma > 0:
            v = v + p.comp_noise_sigma * rng.standard_normal(s)
        b = v > 0
        if p.tau > 0:
            av = np.maximum(np.abs(v), 1e-30)
            t_cum += p.t_bit + p.tau * np.maximum(0.0, np.log(p.v_sat / av))
        else:
            t_cum += p.t_bit
        late = alive & (t_cum > t_avail)
        if late.any():
            timeout_bit[late] = k
            alive &= ~late
        if p.meta_mode == "midcode":
            forced = late  # the timed-out bit -> 1, earlier-dead bits -> 0
        else:
            forced = np.zeros(s, dtype=bool)
        bk = np.where(alive, b, forced)
        prefix = prefix + bk * w[:, k]
        code += bk.astype(np.int64) << (n - 1 - k)
    vout = -0.5 * vfs + (code + 0.5) * p.lsb
    if return_info:
        return vout, {"code": code, "timeout_bit": timeout_bit, "t_cum": t_cum}
    return vout


class SARSlice:
    """One slice with its static random realisation."""

    def __init__(self, p: SliceParams, fs_slice: float, seed: int = 0):
        self.p = p
        self.fs = fs_slice
        rng = np.random.default_rng(seed)
        d = draw_slice_die(p, rng, 1)
        self.weights = d["weights"][0]
        self.comp_os = d["comp_os"][0]

    def convert(self, vin, rng, return_info=False):
        p = self.p
        v = vin + (p.ktc_sigma * rng.standard_normal(len(vin)) if p.ktc_sigma else 0.0)
        if not p.quantize:
            return (v, {}) if return_info else v
        return sar_convert(v, p, self.weights, self.comp_os, rng, p.t_avail(self.fs),
                           return_info=return_info)


def coherent_bin(npts, frac_of_fs):
    """Odd bin closest to frac_of_fs*npts (odd => coprime with power-of-2 npts)."""
    j = int(round(frac_of_fs * npts))
    if j % 2 == 0:
        j -= 1
    return max(j, 1)


def sine_test_slice(sl: SARSlice, fin_frac=0.49, npts=8192, amp_dbfs=-1.0, seed=1):
    j = coherent_bin(npts, fin_frac)
    a = 0.5 * sl.p.vfs * 10 ** (amp_dbfs / 20)
    n = np.arange(npts)
    x = a * np.sin(2 * np.pi * j * n / npts + 0.3)
    rng = np.random.default_rng(seed)
    y = sl.convert(x, rng)
    sndr = sndr_from_samples(y, j)
    return {"sndr_db": sndr, "enob": enob_from_sndr(sndr), "fin_hz": j / npts * sl.fs, "bin": j}


# ----------------------------------------------------------------------------
# time-interleaved array
# ----------------------------------------------------------------------------
@dataclass
class TIParams:
    m: int = 64                 # number of slices
    fs: float = 56e9            # aggregate rate (one sample per UI at 56 GBd)
    slice: SliceParams = field(default_factory=SliceParams)
    os_sigma: float = 1e-3      # per-slice input offset after digital offset cal, V [assumption]
    gain_sigma: float = 0.005   # per-slice relative gain error after cal          [assumption]
    skew_sigma: float = 100e-15  # per-slice timing skew after skew cal, s rms     [assumption]
    jitter_sigma: float = 80e-15  # random sampling-clock jitter, s rms            [assumption]
    f_th: Optional[float] = 35e9  # shared front-end T/H first-order bandwidth; None = ideal [assumption]
    fe_noise_sigma: float = 0.6e-3  # front-end T/H + buffer noise at ADC input, V rms [assumption]

    @property
    def fs_slice(self):
        return self.fs / self.m


class TIADC:
    """M-slice TI SAR array. Static per-die randoms are drawn as unit normals
    from `seed` and scaled by the sigmas, so sweeping one sigma with the same
    seed scales one fixed mismatch pattern (smooth sweeps).
    Skew is made zero-mean (a common delay is just a sampling phase)."""

    def __init__(self, p: TIParams, seed: int = 0):
        self.p = p
        rng = np.random.default_rng(seed)
        m = p.m
        z_os = rng.standard_normal(m)
        z_g = rng.standard_normal(m)
        z_sk = rng.standard_normal(m)
        z_sk -= z_sk.mean()
        self.offset = p.os_sigma * z_os
        self.gain = 1.0 + p.gain_sigma * z_g
        self.skew = p.skew_sigma * z_sk
        d = draw_slice_die(p.slice, rng, m)
        self.weights = d["weights"]
        self.comp_os = d["comp_os"]

    def timing_error(self, n, rng):
        """Per-sample sampling-time error: skew of its slice + random jitter."""
        idx = np.arange(n) % self.p.m
        dt = self.skew[idx]
        if self.p.jitter_sigma > 0:
            dt = dt + self.p.jitter_sigma * rng.standard_normal(n)
        return dt

    def convert(self, vin, rng, return_info=False):
        """vin: samples already taken at the (skewed/jittered) instants,
        after the shared T/H. Applies per-slice gain/offset, noise, SAR."""
        p = self.p
        sp = p.slice
        n = len(vin)
        idx = np.arange(n) % p.m
        v = self.gain[idx] * vin + self.offset[idx]
        sig_n = math.sqrt(p.fe_noise_sigma ** 2 + sp.ktc_sigma ** 2)
        if sig_n > 0:
            v = v + sig_n * rng.standard_normal(n)
        if not sp.quantize:
            return (v, {}) if return_info else v
        return sar_convert(v, sp, self.weights[idx], self.comp_os[idx], rng,
                           sp.t_avail(p.fs_slice), return_info=return_info)


def sine_test_ti(adc: TIADC, fin_frac=0.49, npts=16384, amp_dbfs=-1.0, seed=1,
                 compensate_th=True):
    """Coherent sine test of the TI array. The shared first-order T/H is applied
    exactly (amplitude and phase of a steady-state sine). With compensate_th the
    source amplitude is raised by 1/|H(fin)| so the ADC sees amp_dbfs (i.e. we
    report SNDR at the stated level at the ADC input)."""
    p = adc.p
    j = coherent_bin(npts, fin_frac)
    fin = j / npts * p.fs
    a = 0.5 * p.slice.vfs * 10 ** (amp_dbfs / 20)
    if p.f_th:
        hth = 1.0 / (1.0 + 1j * fin / p.f_th)
    else:
        hth = 1.0 + 0j
    amp = a * (1.0 if compensate_th else abs(hth))
    rng = np.random.default_rng(seed)
    n = np.arange(npts)
    t = n / p.fs + adc.timing_error(npts, rng)
    x = amp * np.sin(2 * np.pi * fin * t + np.angle(hth) + 0.3)
    y = adc.convert(x, rng)
    sndr = sndr_from_samples(y, j)
    return {"sndr_db": sndr, "enob": enob_from_sndr(sndr), "fin_hz": fin, "bin": j}


def sndr_skew_analytic(fin, sigma_t):
    return -20 * np.log10(2 * np.pi * fin * sigma_t)


# ----------------------------------------------------------------------------
# channel / pulse response
# ----------------------------------------------------------------------------
@dataclass
class ChannelParams:
    loss_db: float = 20.0       # channel insertion loss at f_nyq (T/H not included)
    f_nyq: float = 28e9
    skin_frac: float = 0.6      # share of the Nyquist loss from the sqrt(f) term [assumption]
    n_poles: int = 2            # identical real poles carry the rest (dielectric/package-like)
    f_skin0: float = 100e6      # below this the sqrt term flattens (DC-resistance region) [assumption]


def channel_tf(f, cp: Optional[ChannelParams]):
    """Causal analytic channel H(f), DC gain 1.

    Skin-effect-like term: exp(-alpha*(sqrt(s+w0) - sqrt(w0))), s = j*2*pi*f.
    It is analytic in Re(s) > -w0 (causal), |H| ~ exp(-alpha*sqrt(pi f)) for
    f >> f_skin0, and its tail decays like exp(-w0 t) instead of t^-1.5.
    Remaining loss: n_poles identical first-order poles.
    """
    f = np.asarray(f, dtype=float)
    if cp is None or cp.loss_db <= 0:
        return np.ones_like(f, dtype=complex)
    w0 = 2 * np.pi * cp.f_skin0
    def sk(ff):
        return np.sqrt(1j * 2 * np.pi * ff + w0) - math.sqrt(w0)
    l_skin = cp.loss_db * cp.skin_frac
    l_pole = cp.loss_db - l_skin
    alpha = l_skin / (20 * math.log10(math.e) * np.real(sk(cp.f_nyq)))
    h = np.exp(-alpha * sk(f))
    if l_pole > 0 and cp.n_poles > 0:
        r = 10 ** (l_pole / (10 * cp.n_poles)) - 1.0  # (f_nyq/fp)^2
        fp = cp.f_nyq / math.sqrt(r)
        h = h / (1 + 1j * f / fp) ** cp.n_poles
    return h


def ctle_tf(f, peak_db, f_p1=28e9, f_p2=56e9):
    """Simple 1-zero/2-pole peaking CTLE, DC gain 1, high-frequency boost
    ~ peak_db relative to DC (zero at f_p1/10^(peak/20)). [assumption: ideal,
    noiseless, linear; its noise is lumped into fe_noise_sigma]"""
    f = np.asarray(f, dtype=float)
    if not peak_db:
        return np.ones_like(f, dtype=complex)
    f_z = f_p1 / 10 ** (peak_db / 20)
    return (1 + 1j * f / f_z) / ((1 + 1j * f / f_p1) * (1 + 1j * f / f_p2))


def pulse_response(cp: Optional[ChannelParams], baud=56e9, f_th=35e9, osr=64,
                   span_ui=1024, keep_pre=8, keep_post=300, ctle_peak_db=0.0):
    """NRZ (1-UI rectangular) pulse through channel and shared T/H pole.

    Returns baud-spaced samples h0 = p(t_pk + kT), h1 = p'(.), h2 = p''(.)
    (derivatives used for skew/jitter via 2nd-order Taylor), index jm of the
    main cursor, and the fine waveform for plotting. Sampling phase = pulse
    peak (a simplification; a real baud-rate CDR, e.g. Mueller-Muller, locks
    near it)."""
    T = 1.0 / baud
    if (cp is None or cp.loss_db <= 0) and not f_th and not ctle_peak_db:
        return {"h0": np.array([1.0]), "h1": np.zeros(1), "h2": np.zeros(1), "jm": 0,
                "t": None, "p": None, "ideal": True}
    nfft = osr * span_ui
    dt = T / osr
    f = np.fft.rfftfreq(nfft, dt)
    h = channel_tf(f, cp) * ctle_tf(f, ctle_peak_db)
    if f_th:
        h = h / (1 + 1j * f / f_th)
    rect = T * np.sinc(f * T) * np.exp(-1j * np.pi * f * T)
    hp = h * rect
    w = 2j * np.pi * f
    p0 = np.fft.irfft(hp, nfft) / dt
    p1 = np.fft.irfft(hp * w, nfft) / dt
    p2 = np.fft.irfft(hp * w * w, nfft) / dt
    ipk = int(np.argmax(p0))
    ks = np.arange(-keep_pre, keep_post + 1)
    ii = (ipk + ks * osr) % nfft
    return {"h0": p0[ii], "h1": p1[ii], "h2": p2[ii], "jm": keep_pre,
            "t": np.arange(nfft) * dt, "p": p0, "ipk": ipk, "ideal": False}


# ----------------------------------------------------------------------------
# PAM4 link
# ----------------------------------------------------------------------------
@dataclass
class LinkParams:
    n_sym: int = 1_000_000
    n_train: int = 100_000      # symbols for LS (data-aided MMSE) FFE/DFE fit
    ffe_pre: int = 2
    ffe_post: int = 8
    dfe_taps: int = 1           # 0 or 1
    agc_quantile: float = 1 - 1e-4  # |y| quantile mapped to agc_target * Vfs/2
    agc_target: float = 0.95
    awgn_sigma: float = 0.0     # extra Gaussian noise at ADC input (after AGC), V rms
    ctle_peak_db: Optional[float] = None  # None -> auto: min(0.5*loss, 12 dB) [assumption]


GRAY_BITS = {-3: (0, 0), -1: (0, 1), 1: (1, 1), 3: (1, 0)}


def _slice_pam4(z):
    return np.clip(2 * np.floor(z / 2) + 1, -3, 3)


def pam4_link(adc: Optional[TIADC], cp: Optional[ChannelParams], lp: LinkParams = LinkParams(),
              seed=7, baud=56e9, vfs=None, pulse=None):
    """Simulate PAM4 symbols -> channel+T/H pulse response -> sampled at one
    sample per UI with per-sample timing error (skew+jitter) -> TI ADC ->
    LS-fitted FFE (+1-tap DFE) -> slicer. adc=None means an ideal ADC
    (no quantisation, no timing error, no noise beyond lp.awgn_sigma)."""
    rng = np.random.default_rng(seed)
    n = lp.n_sym
    a = rng.integers(0, 4, n) * 2 - 3  # uniform i.i.d. PAM4 levels (PRBS-like)
    a = a.astype(float)
    f_th = adc.p.f_th if adc is not None else None
    if pulse is None:
        pk = lp.ctle_peak_db
        if pk is None:
            pk = min(0.5 * cp.loss_db, 12.0) if cp is not None else 0.0
        pulse = pulse_response(cp, baud=baud, f_th=f_th, ctle_peak_db=pk)
    h0, h1, h2, jm = pulse["h0"], pulse["h1"], pulse["h2"], pulse["jm"]
    if vfs is None:
        vfs = adc.p.slice.vfs if adc is not None else 0.6
    y0 = fftconvolve(a, h0)[:n]
    scale = lp.agc_target * 0.5 * vfs / np.quantile(np.abs(y0), lp.agc_quantile)
    y = y0
    if adc is not None and (adc.p.skew_sigma > 0 or adc.p.jitter_sigma > 0) and np.any(h1):
        dt = adc.timing_error(n, rng)
        y = y0 + dt * fftconvolve(a, h1)[:n] + 0.5 * dt * dt * fftconvolve(a, h2)[:n]
    y = y * scale
    if lp.awgn_sigma > 0:
        y = y + lp.awgn_sigma * rng.standard_normal(n)
    info = {}
    if adc is not None:
        d, info = adc.convert(y, rng, return_info=True)
    else:
        d = y
    # regressors: d[k + jm + i], i in [-post, pre], to estimate a[k]
    taps = np.arange(-lp.ffe_post, lp.ffe_pre + 1)
    k0 = lp.ffe_post + 1  # first usable symbol index (also leaves room for DFE)
    k1 = n - jm - lp.ffe_pre - 1
    ks = np.arange(k0, k1)
    X = np.stack([d[ks + jm + i] for i in taps], axis=1)
    X = np.concatenate([X, np.ones((len(ks), 1))], axis=1)  # DC term (global offset)
    if lp.dfe_taps:
        X = np.concatenate([X, a[ks - 1][:, None]], axis=1)
    tr = slice(0, lp.n_train)
    coef, *_ = np.linalg.lstsq(X[tr], a[ks][tr], rcond=None)
    nff = len(taps) + 1
    z_ffe = X[:, :nff] @ coef[:nff]
    at = a[ks]
    if lp.dfe_taps:
        b = coef[nff]
        # soft error with correct past decisions (for SNR), then real DFE loop
        z_soft = z_ffe + b * a[ks - 1]
        dec = np.empty(len(ks))
        prev = a[k0 - 1]
        zl = z_ffe.tolist()
        lvl = (-3.0, -1.0, 1.0, 3.0)
        for i, zf in enumerate(zl):
            zz = zf + b * prev
            prev = lvl[min(3, max(0, int((zz + 4.0) // 2)))]
            dec[i] = prev
    else:
        b = 0.0
        z_soft = z_ffe
        dec = _slice_pam4(z_ffe)
    te = slice(lp.n_train, None)  # evaluate on data not used for the fit
    err = z_soft[te] - at[te]
    mse = float(np.mean(err ** 2))
    snr = 5.0 / mse
    genie_err = int((_slice_pam4(z_soft[te]) != at[te]).sum())  # no error propagation
    sym_err = dec[te] != at[te]
    n_test = int(sym_err.size)
    n_sym_err = int(sym_err.sum())
    # Gray-coded bit errors
    b_tx = np.stack([np.isin(at[te], (1, 3)), np.isin(at[te], (-1, 1))], 1)
    b_rx = np.stack([np.isin(dec[te], (1, 3)), np.isin(dec[te], (-1, 1))], 1)
    n_bit_err = int((b_tx != b_rx).sum())
    out = {
        "snr_db": 10 * np.log10(snr),
        "ser_counted": n_sym_err / n_test,
        "ber_counted": n_bit_err / (2 * n_test),
        "n_sym_err": n_sym_err,
        "n_bit_err": n_bit_err,
        "n_test_sym": n_test,
        "ser_genie": genie_err / n_test,
        "ser_gauss": float(pam4_ser_from_snr(snr)),
        "ber_gauss": float(pam4_ber_from_snr(snr)),
        "ffe": coef[:len(taps)].tolist(),
        "dfe": float(b),
        "agc_scale": float(scale),
        "main_cursor": float(h0[jm]),
    }
    if info and "timeout_bit" in info:
        out["meta_rate"] = float(np.mean(info["timeout_bit"] >= 0))
    return out


# ----------------------------------------------------------------------------
# metastability analytic estimate
# ----------------------------------------------------------------------------
def meta_rate_analytic(p: SliceParams, slack):
    """Single-event approximation of the timeout probability per conversion
    for a uniform full-scale input: one decision with |v| < v_sat*exp(-slack/tau)
    exhausts the slack. Bit k's residue (k=1 MSB) is ~uniform over Vfs/2^(k-1),
    density 2^(k-1)/Vfs at zero, so P ~ 2*v_sat*exp(-slack/tau)*(2^N - 1)/Vfs.
    Ignores the extra time other bits already use (so it is optimistic)."""
    return np.minimum(1.0, 2 * p.v_sat * np.exp(-np.asarray(slack) / p.tau)
                      * (2 ** p.nbits - 1) / p.vfs)


def nominal_slack(p: SliceParams, fs_slice):
    return p.t_avail(fs_slice) - p.nbits * p.t_bit


__all__ = [n for n in dir() if not n.startswith("_")]
