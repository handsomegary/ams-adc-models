"""Behavioral model of an error-feedback noise-shaping SAR ADC (NS-SAR).

Purpose: find what limits a 10 MHz, >=80 dB NS-SAR with small sampling caps,
and how much kT/C noise shaping buys. Pure behavioral, no transistors.

Signal model (differential, volts):
    v[n]   = u[n] + n_s[n] + L(z){e_fb}[n]          value presented to the SAR
    q[n]   = SAR(v[n]) with comparator noise per decision and DAC mismatch
    e[n]   = v[n] - dac_actual[n]                    true residue left on the DAC
    e_fb   = e + n_r - shape_ktc * n_s               residue fed to the loop filter
    y[n]   = ideal digital code of q[n]              ADC output
so  y = u + NTF*(-e) + L*n_r + (1 - shape_ktc*L)*n_s + mismatch,  NTF = 1 - L.
The loop filter L(z) = (1+gain_err) * (1 - (1-z^-1)^order); gain_err models the
gain error of the dynamic amplifier / passive integrator.
"""
import json
import math
import numpy as np

K_B = 1.380649e-23


def make_L(order, gain_err=0.0):
    """FIR coefficients of L(z)=1-(1-z^-1)^order (index k -> z^-k), scaled."""
    # coefficients of (1 - z^-1)^order in powers of z^-1
    coeffs = np.array([math.comb(order, k) * (-1) ** k for k in range(order + 1)], float)
    L = -coeffs[1:]                             # L = 1 - NTF, k = 1..order
    return L * (1.0 + gain_err)


def simulate(p, rng):
    n_pts = p["n_pts"]
    fs = 2.0 * p["bw"] * p["osr"]
    nbit = p["nbit"]
    vfs = p["vfs"]                                # differential full scale, peak
    lsb = 2.0 * vfs / 2 ** nbit
    # coherent input: prime bin near bw/3
    k_sig = int(round(n_pts * (p["bw"] / 3.0) / fs))
    while any(k_sig % d == 0 for d in range(2, int(math.sqrt(k_sig)) + 1)) or k_sig % 2 == 0:
        k_sig += 1
    amp = vfs * 10 ** (p["amp_dbfs"] / 20.0)
    n = np.arange(n_pts)
    u = amp * np.sin(2 * np.pi * k_sig * n / n_pts)

    temp = 300.0
    sig_ktc = math.sqrt(2 * K_B * temp / p["cs"]) if p["cs"] > 0 else 0.0
    n_s = rng.normal(0, sig_ktc, n_pts)
    n_r = rng.normal(0, p["sigma_r"], n_pts)

    # binary DAC weights (in LSB) with unit-cap mismatch: sigma grows with sqrt(units)
    ideal_w = 2.0 ** np.arange(nbit - 1, -1, -1)
    act_w = ideal_w + rng.normal(0, p["sigma_unit"], nbit) * np.sqrt(ideal_w)

    L = make_L(p["order"], p["gain_err"])
    hist = np.zeros(len(L))                       # past e_fb, hist[0] = e_fb[n-1]
    y = np.zeros(n_pts)
    sig_c = p["sigma_comp"]
    shape = p["shape_ktc"]
    for i in range(n_pts):
        v = u[i] + n_s[i] + float(np.dot(L, hist))
        # SAR search on actual DAC, input offset to unipolar code space
        x = v / lsb + 2 ** (nbit - 1)             # in LSB, ideal range 0..2^nbit
        code_bits = np.zeros(nbit)
        acc = 0.0
        for b in range(nbit):
            trial = acc + act_w[b]
            if x + rng.normal(0, sig_c / lsb) >= trial:
                acc = trial
                code_bits[b] = 1.0
        dac_actual = (acc - 2 ** (nbit - 1)) * lsb
        code_ideal = (float(np.dot(code_bits, ideal_w)) - 2 ** (nbit - 1) + 0.5) * lsb
        dac_actual += 0.5 * lsb                    # mid-tread centring
        e = v - dac_actual
        e_fb = e + n_r[i] - shape * n_s[i]
        hist = np.roll(hist, 1)
        hist[0] = e_fb
        y[i] = code_ideal
    return y, fs, k_sig


def sndr(y, fs, k_sig, bw):
    n_pts = len(y)
    win = np.hanning(n_pts)
    spec = np.abs(np.fft.rfft((y - y.mean()) * win)) ** 2
    kb = int(bw / fs * n_pts)
    sig_bins = range(max(k_sig - 3, 1), k_sig + 4)
    p_sig = spec[list(sig_bins)].sum()
    p_nd = spec[4:kb + 1].sum() - spec[list(sig_bins)].sum()
    return 10 * np.log10(p_sig / p_nd), spec


NOMINAL = dict(
    n_pts=2 ** 15, bw=10e6, osr=8, nbit=8, order=2, vfs=0.9, amp_dbfs=-1.0,
    cs=200e-15, sigma_r=0.0, sigma_comp=0.0, gain_err=0.0, sigma_unit=0.0,
    shape_ktc=0,
)


def run(over, seed=1):
    p = dict(NOMINAL)
    p.update(over)
    y, fs, k = simulate(p, np.random.default_rng(seed))
    return sndr(y, fs, k, p["bw"])[0]


if __name__ == "__main__":
    print(json.dumps({"ideal_o2": run({"cs": 0})}))
