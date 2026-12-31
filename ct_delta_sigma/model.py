"""Behavioral model of a continuous-time delta-sigma modulator (numpy only).

Architecture: 3rd-order CIFF loop filter (three active-RC integrators, optional
resonator around integrators 2-3 for an optimized NTF zero), multi-bit quantizer,
NRZ feedback DAC into the first integrator, excess loop delay (ELD) compensated by
a direct DAC path k0 to the quantizer input.

Design flow (all done here, no scipy):
  1. NTF(z): zeros at DC (and optionally at the optimal in-band frequency),
     poles from a Butterworth high-pass mapped by the bilinear transform, with the
     corner tuned by bisection so that max|NTF| = Hinf (Lee criterion style).
  2. Loop filter L(z) = 1/NTF - 1, impulse response l[n].
  3. Impulse-invariant (pulse-invariant) CT equivalent: the CIFF coefficients and
     k0 are chosen so the sampled NRZ-DAC pulse response of the CT loop filter
     equals l[n]. The sampled response is computed exactly from the state-space
     model with matrix exponentials (expm written here: scaling and squaring).
  4. Simulation: exact sampled-data state update per clock period, including the
     CT input sine (closed form), so the only approximations are the ones in the
     circuit model itself.

Non-idealities: integrator finite DC gain and finite GBW (single-pole op amp,
two states per integrator), RC time-constant variation, ELD mismatch, DAC clock
jitter (edge timing error), quantizer metastability as a signal-dependent extra
delay. Time is normalized to Ts = 1. Input full scale = DAC levels +-1.
All defaults are estimates typical of recent ~28 nm designs, not measured.
"""
from dataclasses import dataclass
import numpy as np


# ----------------------------------------------------------------------------
# linear-algebra helpers
# ----------------------------------------------------------------------------
def expm(M):
    """Matrix exponential, scaling and squaring with an 18-term Taylor series."""
    M = np.asarray(M, dtype=complex if np.iscomplexobj(M) else float)
    nrm = np.linalg.norm(M, 1)
    s = max(0, int(np.ceil(np.log2(nrm))) + 1) if nrm > 0.5 else 0
    X = M / 2.0 ** s
    E = np.eye(M.shape[0], dtype=M.dtype)
    term = np.eye(M.shape[0], dtype=M.dtype)
    for k in range(1, 19):
        term = term @ X / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def expm_int(A, B, t):
    """Return (e^{At}, int_0^t e^{As} ds B) via the augmented-matrix trick."""
    n, m = A.shape[0], B.shape[1]
    Z = np.zeros((n + m, n + m))
    Z[:n, :n] = A
    Z[:n, n:] = B
    E = expm(Z * t)
    return E[:n, :n], E[:n, n:]


def polyval_z(c, z):
    """Evaluate a polynomial with descending coefficients at z."""
    return np.polyval(c, z)


def impulse_response(b, a, n):
    """Impulse response of B(z^-1)/A(z^-1), a[0] = 1 (coefficients of z^0, z^-1, ...)."""
    b = np.concatenate([b, np.zeros(max(0, n - len(b)))])
    h = np.zeros(n)
    for k in range(n):
        acc = b[k]
        for i in range(1, min(len(a), k + 1)):
            acc -= a[i] * h[k - i]
        h[k] = acc
    return h


def lfilter(b, a, x):
    """Direct-form filter, a[0] = 1 (used by the tests)."""
    y = np.zeros(len(x))
    for k in range(len(x)):
        acc = 0.0
        for i in range(len(b)):
            if k - i >= 0:
                acc += b[i] * x[k - i]
        for i in range(1, len(a)):
            if k - i >= 0:
                acc -= a[i] * y[k - i]
        y[k] = acc
    return y


# ----------------------------------------------------------------------------
# NTF synthesis
# ----------------------------------------------------------------------------
def ntf_zeros(order, osr, opt):
    if not opt:
        return np.ones(order, complex)
    w_b = np.pi / osr
    if order == 3:
        th = np.sqrt(3 / 5) * w_b
        return np.array([1, np.exp(1j * th), np.exp(-1j * th)])
    if order == 2:
        th = np.sqrt(1 / 3) * w_b
        return np.array([np.exp(1j * th), np.exp(-1j * th)])
    if order == 4:
        a = np.sqrt(3 / 7 + np.sqrt(9 / 49 - 3 / 35))
        b = np.sqrt(3 / 7 - np.sqrt(9 / 49 - 3 / 35))
        return np.exp(1j * w_b * np.array([a, -a, b, -b]))
    if order == 1:
        return np.ones(1, complex)
    raise ValueError("order 1-4 supported")


def _poles(order, wc):
    k = np.arange(1, order + 1)
    p_s = wc * np.exp(1j * np.pi * (2 * k + order - 1) / (2 * order))  # Butterworth
    return (1 + p_s / 2) / (1 - p_s / 2)                                # bilinear, T = 1


def synthesize_ntf(order=3, osr=16, hinf=1.5, opt=True):
    """Return (num, den) of NTF(z) as real descending polynomials in z (both monic)."""
    zeros = ntf_zeros(order, osr, opt)
    num = np.real(np.poly(zeros))
    w = np.linspace(0, np.pi, 4097)
    zz = np.exp(1j * w)

    def peak(wc):
        den = np.real(np.poly(_poles(order, wc)))
        return np.max(np.abs(polyval_z(num, zz) / polyval_z(den, zz)))

    # peak(wc) is not monotone when the zeros are not at DC (poles very close to
    # z = 1 do not cancel them), so bracket the crossing on the rising side first.
    grid = np.logspace(-3, np.log10(50.0), 300)
    pk = np.array([peak(wc) for wc in grid])
    ok = np.nonzero(pk <= hinf)[0]
    if len(ok) == 0:
        raise ValueError("cannot reach the requested Hinf")
    i = ok[-1]
    lo, hi = grid[i], grid[min(i + 1, len(grid) - 1)]
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if peak(mid) > hinf:
            hi = mid
        else:
            lo = mid
    den = np.real(np.poly(_poles(order, lo)))
    return num, den


def ntf_eval(num, den, w):
    z = np.exp(1j * np.asarray(w))
    return polyval_z(num, z) / polyval_z(den, z)


def loop_filter_impulse(num, den, n=64):
    """l[n] of L(z) = 1/NTF - 1 = (den - num)/num (monic polynomials -> l[0] = 0)."""
    return impulse_response(den - num, num, n)


def inband_noise_gain(num, den, osr, npts=20001):
    """(1/pi) * int_0^{pi/OSR} |NTF|^2 dw."""
    w = np.linspace(0, np.pi / osr, npts)
    h2 = np.abs(ntf_eval(num, den, w)) ** 2
    return np.trapezoid(h2, w) / np.pi if hasattr(np, "trapezoid") else np.trapz(h2, w) / np.pi


def sqnr_theory(num, den, osr, nlev, amp):
    """Linear model: white quantization noise Delta^2/12 shaped by the NTF."""
    delta = 2.0 / (nlev - 1)
    q = delta ** 2 / 12 * inband_noise_gain(num, den, osr)
    return 10 * np.log10(amp ** 2 / 2 / q)


# ----------------------------------------------------------------------------
# CT loop filter (CIFF) and its DT equivalent
# ----------------------------------------------------------------------------
@dataclass
class CTDSMParams:
    fs: float = 1.6e9          # sample rate (estimate, typical wideband CTDSM)
    bw: float = 50e6           # signal bandwidth -> OSR 16
    order: int = 3
    nlev: int = 16             # 4-bit quantizer (16 levels, mid-rise)
    hinf: float = 2.0          # NTF out-of-band gain (aggressive; ok for a 4-bit quantizer)
    opt_zero: bool = True      # optimized NTF zero (resonator g)
    eld_design: float = 0.25   # ELD (fraction of Ts) the coefficients are designed for
    eld: float = None          # actual ELD; None -> equal to eld_design
    rc_var: float = 0.0        # relative change of all integrator gains 1/RC (+0.2 = RC 17 % small)
    a0: float = None           # op-amp DC gain (V/V); None = infinite
    gbw: float = None          # op-amp gain-bandwidth (Hz); None = infinite
    jitter: float = 0.0        # DAC clock rms jitter (s)
    tau_regen: float = 0.0     # comparator regeneration time constant (s), 0 = off;
                               # decisions are retimed after the ELD window
    seed: int = 5

    @property
    def osr(self):
        return self.fs / (2 * self.bw)

    @property
    def delta(self):
        return 2.0 / (self.nlev - 1)


def ideal_ct_matrices(order, g):
    """Ideal integrators, unity gain per Ts. x' = A x + B_dac v + B_in u."""
    A = np.zeros((order, order))
    for i in range(1, order):
        A[i, i - 1] = 1.0
    if order >= 3 and g:
        A[1, 2] = -g                      # resonator around integrators 2-3
    B_dac = np.zeros((order, 1))
    B_dac[0, 0] = -1.0
    B_in = np.zeros((order, 1))
    B_in[0, 0] = 1.0
    return A, B_dac, B_in


def dt_matrices(A, B_dac, eld):
    """Exact sampled-data update with an NRZ DAC delayed by eld (0 <= eld < 1).

    x[n+1] = Phi x[n] + G0 v[n] + G1 v[n-1]
    """
    Phi, _ = expm_int(A, B_dac, 1.0)
    Pa, Ia = expm_int(A, B_dac, 1.0 - eld)   # v[n] active for the last (1-eld)
    Pb, Ib = expm_int(A, B_dac, eld)         # v[n-1] active for the first eld
    G0 = Ia[:, 0]
    G1 = (Pa @ Ib)[:, 0]
    return Phi, G0, G1


def pulse_response_basis(A, B_dac, eld, n):
    """Sampled DAC pulse response of every state (rows: sample, cols: state)."""
    Phi, G0, G1 = dt_matrices(A, B_dac, eld)
    X = np.zeros((n, A.shape[0]))
    x = np.zeros(A.shape[0])
    vprev = 0.0
    for k in range(n):
        X[k] = x
        v = 1.0 if k == 0 else 0.0
        x = Phi @ x + G0 * v + G1 * vprev
        vprev = v
    return X


def design_ciff(p, nfit=48):
    """Fit CIFF coefficients c (and ELD path k0) to the target loop filter.

    Quantizer input y[n] = c . x[n] - k0 v[n-1]; DT target: y = U - sum l[k] v[n-k].
    """
    num, den = synthesize_ntf(p.order, p.osr, p.hinf, p.opt_zero)
    l = loop_filter_impulse(num, den, nfit)
    zeros = np.roots(num)
    th = np.max(np.abs(np.angle(zeros)))
    g = th ** 2 if (p.opt_zero and p.order >= 3) else 0.0
    A, B_dac, B_in = ideal_ct_matrices(p.order, g)
    X = pulse_response_basis(A, B_dac, p.eld_design, nfit)
    # columns: c_1..c_order, then k0 (enters at sample 1 with sign -1)
    M = np.zeros((nfit, p.order + 1))
    M[:, :p.order] = X
    M[1, p.order] = -1.0
    target = -l                          # y_pulse = -l
    rows = slice(1, nfit)
    coef, *_ = np.linalg.lstsq(M[rows], target[rows], rcond=None)
    resid = np.max(np.abs(M[rows] @ coef - target[rows]))
    return dict(c=coef[:p.order], k0=coef[p.order], g=g, num=num, den=den, l=l,
                fit_residual=resid, A=A, B_dac=B_dac, B_in=B_in)


def build_ct(p, d):
    """Actual (non-ideal) CT model. Returns A, B_dac, B_in, C (output row)."""
    order = p.order
    wi = 1.0 + p.rc_var
    if p.a0 is None and p.gbw is None:
        A = d["A"] * wi
        return A, d["B_dac"] * wi, d["B_in"] * wi, d["c"].copy()
    # two states per integrator: q (cap voltage), w (= -Vout, the integrator output)
    a0 = 1e7 if p.a0 is None else p.a0
    wt = 2 * np.pi * (p.gbw if p.gbw is not None else 1e4 * p.fs) / p.fs
    wp = wt / a0
    n = 2 * order
    A = np.zeros((n, n))
    B_dac = np.zeros((n, 1))
    B_in = np.zeros((n, 1))
    for i in range(order):
        q, w = 2 * i, 2 * i + 1
        # dq/dt = wi (u_i - q + w), dw/dt = wp (a0 q - (1 + a0) w)
        A[q, q] += -wi
        A[q, w] += wi
        A[w, q] += wp * a0
        A[w, w] += -wp * (1 + a0)
    # inputs u_i: u_1 = u_in - v, u_2 = w_1 - g w_3, u_3 = w_2
    B_dac[0, 0] = -wi
    B_in[0, 0] = wi
    for i in range(1, order):
        A[2 * i, 2 * (i - 1) + 1] += wi
    if order >= 3 and d["g"]:
        A[2, 5] += -d["g"] * wi
    C = np.zeros(n)
    C[1::2] = d["c"]
    return A, B_dac, B_in, C


# ----------------------------------------------------------------------------
# simulation
# ----------------------------------------------------------------------------
def coherent_bin(fs, n, f_target):
    k = int(round(f_target / fs * n))
    if k % 2 == 0:
        k += 1
    return max(k, 1)


def input_drive(A, B_in, amp, w, n):
    """Exact state increment per period from u(t) = amp sin(w t) (t in Ts units)."""
    m = A.shape[0]
    Phi = expm(A)
    M = np.linalg.solve(1j * w * np.eye(m) - A, (np.exp(1j * w) * np.eye(m) - Phi) @ B_in[:, 0])
    ph = np.exp(1j * w * np.arange(n))
    return np.imag(amp * ph[:, None] * M[None, :])


def quantize(y, nlev):
    delta = 2.0 / (nlev - 1)
    k = np.clip(np.round((y + 1) / delta), 0, nlev - 1)
    return -1 + k * delta


def simulate(p, n=2 ** 15, amp=0.5, f_target=None, design=None, drive=None,
             return_states=False):
    """Run the modulator. Returns dict(v, y, k_sig, xmax, overload)."""
    d = design_ciff(p) if design is None else design
    A, B_dac, B_in, C = build_ct(p, d)
    eld = p.eld_design if p.eld is None else p.eld
    Phi, G0, G1 = dt_matrices(A, B_dac, eld)
    Pj, _ = expm_int(A, B_dac, 1.0 - eld)
    J = (Pj @ B_dac)[:, 0]                  # impulse at the DAC edge -> next sample
    f_target = p.bw / 5 if f_target is None else f_target
    k = coherent_bin(p.fs, n, f_target)
    w = 2 * np.pi * k / n
    W = input_drive(A, B_in, amp, w, n) if drive is None else drive
    rng = np.random.default_rng(p.seed)
    sj = p.jitter * p.fs
    dj = sj * rng.standard_normal(n) if sj > 0 else np.zeros(n)
    tr = p.tau_regen * p.fs
    k0 = d["k0"]
    delta = p.delta
    nlev = p.nlev
    x = np.zeros(A.shape[0])
    v = np.zeros(n)
    y = np.zeros(n)
    vprev = 0.0
    xmax = 0.0
    t_win = max(eld, 1e-3)               # retiming window in Ts (= ELD)
    n_meta = 0
    for i in range(n):
        yi = C @ x - k0 * vprev
        kq = round((yi + 1) / delta)
        kq = 0 if kq < 0 else (nlev - 1 if kq > nlev - 1 else kq)
        vi = -1 + kq * delta
        x = Phi @ x + G0 * vi + G1 * vprev + W[i]
        if dj[i] != 0.0:
            # clock jitter moves the edge of every DAC unit element
            x = x + J * ((vprev - vi) * dj[i])
        if tr > 0:
            # metastability with a retimed quantizer: the comparator nearest to y
            # needs tau*ln((Delta/2)/|y - thr|) to resolve. If that exceeds the
            # retiming window (the ELD), its unit DAC element is driven at half
            # level while the digital output takes a random value: an unshaped
            # +-Delta/2 error between what the loop fed back and what is output.
            frac = (yi + 1) / delta - kq
            t_idx = kq + (0.5 if frac >= 0 else -0.5)
            dist = abs(frac - (0.5 if frac >= 0 else -0.5)) * delta + 1e-300
            if i > 0 and 0 < t_idx < nlev - 1 and tr * np.log(delta / 2 / dist) > t_win:
                out_now = 1 if kq > t_idx else 0
                v_dac = vi + delta * (0.5 - out_now)
                x = x + (G0 * (v_dac - vi))                 # loop saw the half level
                vi = vi + delta * (rng.integers(0, 2) - out_now)  # random digital bit
                n_meta += 1
                v_fb = v_dac
            else:
                v_fb = vi
        else:
            v_fb = vi
        y[i] = yi
        v[i] = vi
        vprev = v_fb
        ax = np.max(np.abs(x))
        if ax > xmax:
            xmax = ax
        if xmax > 1e6:                      # diverged
            v[i + 1:] = v[i]
            break
    over = float(np.mean(np.abs(y) > 1 + delta / 2))
    return dict(v=v, y=y, k_sig=k, xmax=xmax, overload=over, design=d,
                meta_rate=n_meta / n)


# ----------------------------------------------------------------------------
# spectrum
# ----------------------------------------------------------------------------
def periodic_hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def spectrum_metrics(v, fs, bw, k_sig, n_harm=5):
    n = len(v)
    Y = np.fft.rfft((v - np.mean(v)) * periodic_hann(n))
    P = np.abs(Y) ** 2
    nb = int(np.floor(bw / fs * n))
    sp = 2
    sig = list(range(k_sig - sp, k_sig + sp + 1))
    mask = np.zeros(len(P), bool)
    mask[sp + 1:nb + 1] = True
    mask[sig] = False
    p_sig = P[sig].sum()
    p_nd = P[mask].sum()
    p_h = 0.0
    for h in range(2, n_harm + 1):
        kb = h * k_sig
        bb = [j for j in range(kb - sp, kb + sp + 1) if 0 <= j < len(P) and mask[j]]
        p_h += P[bb].sum() if bb else 0.0
    return dict(sndr=10 * np.log10(p_sig / p_nd),
                snr=10 * np.log10(p_sig / max(p_nd - p_h, 1e-300)), P=P, nb=nb)


def measure(p, n=2 ** 15, amp=0.5, **kw):
    r = simulate(p, n=n, amp=amp, **kw)
    s = spectrum_metrics(r["v"], p.fs, p.bw, r["k_sig"])
    s.update(xmax=r["xmax"], overload=r["overload"], v=r["v"])
    return s


def ntf_actual(p, d, w):
    """NTF of the actual (non-ideal) CT loop, from its exact DT equivalent.

    y[n] = C x[n] - k0 v[n-1],  x[n+1] = Phi x[n] + G0 v[n] + G1 v[n-1]
    L(z) = -(C (zI - Phi)^-1 (G0 + G1/z) - k0/z),  NTF = 1 / (1 + L).
    """
    A, B_dac, B_in, C = build_ct(p, d)
    eld = p.eld_design if p.eld is None else p.eld
    Phi, G0, G1 = dt_matrices(A, B_dac, eld)
    m = A.shape[0]
    out = []
    for wk in np.atleast_1d(w):
        z = np.exp(1j * wk)
        hx = np.linalg.solve(z * np.eye(m) - Phi, G0 + G1 / z)
        L = -(C @ hx - d["k0"] / z)
        out.append(1 / (1 + L))
    return np.array(out)


FREQS = (1 / 5, 1 / 4.3, 1 / 3.7)       # input frequencies, fraction of BW


def measure_avg(p, n=2 ** 15, amp=0.5, freqs=FREQS):
    """SNDR averaged (in power) over a few input frequencies.

    A multi-bit loop is deterministic but chaotic: a tiny change flips some
    quantizer decisions and moves a single-tone SNDR by +-0.5-1 dB. Averaging
    over frequencies makes sweep curves readable.
    """
    out = []
    xm = 0.0
    ov = 0.0
    for f in freqs:
        r = measure(p, n=n, amp=amp, f_target=f * p.bw)
        out.append(r["sndr"])
        xm = max(xm, r["xmax"])
        ov = max(ov, r["overload"])
    sndr = -10 * np.log10(np.mean(10 ** (-np.array(out) / 10)))
    return dict(sndr=sndr, sndr_each=out, xmax=xm, overload=ov)


def snr_jitter_theory(p, v, amp):
    """NRZ DAC jitter: input-referred error e[n] = (v[n]-v[n-1]) dt_n / Ts, white."""
    dv = np.diff(v)
    var_e = np.var(dv) * (p.jitter * p.fs) ** 2
    return 10 * np.log10(amp ** 2 / 2 / (var_e / p.osr))
