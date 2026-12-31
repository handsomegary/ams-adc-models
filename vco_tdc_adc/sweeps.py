"""Sweeps for the time-domain ADC models. Writes results.json and fig_*.png.

Run from this folder:  python3 sweeps.py      (about 1-2 minutes on 4 cores)
"""
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as m

HERE = os.path.dirname(os.path.abspath(__file__))
AMP = 0.9          # input amplitude, -0.9 dBFS
N = 2 ** 15
BASE = m.VCOParams()
DEFAULT = replace(BASE, a3=0.03, pn_dbc=-95.0, phase_mismatch=0.03)  # "realistic" estimate


def run_vco(args):
    kind, p = args
    f = m.vco_adc_open if kind == "open" else m.vco_adc_closed
    y, k = f(p, n=N, amp=AMP)
    r = m.spectrum_metrics(y, p.fs, p.bw, k)
    return dict(sndr=r["sndr"], snr=r["snr"], hd3=r["hd3"])


def pmap(pool, jobs):
    return pool.map(run_vco, jobs)


def main():
    t0 = time.time()
    res = {"defaults": {k: v for k, v in DEFAULT.__dict__.items()},
           "amp": AMP, "n_fft": N}
    pool = Pool(4)

    # 1. SQNR vs OSR (ideal VCO) -------------------------------------------------
    osrs = [8, 16, 32, 64, 128]
    jobs = []
    for o in osrs:
        p = replace(BASE, bw=BASE.fs / (2 * o))
        jobs += [("open", p), ("closed", p)]
    out = pmap(pool, jobs)
    sq_open = [out[2 * i]["sndr"] for i in range(len(osrs))]
    sq_closed = [out[2 * i + 1]["sndr"] for i in range(len(osrs))]
    th1 = [m.sqnr_first_order(replace(BASE, bw=BASE.fs / (2 * o)), AMP) for o in osrs]
    th2 = [m.sqnr_second_order(replace(BASE, bw=BASE.fs / (2 * o)), AMP) for o in osrs]
    res["osr_sweep"] = dict(osr=osrs, open=sq_open, closed=sq_closed,
                            theory_1st=th1, theory_2nd=th2)

    # 2. SNDR vs Kvco curvature ---------------------------------------------------
    a3s = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    jobs = []
    for a in a3s:
        jobs += [("open", replace(BASE, a3=a)), ("closed", replace(BASE, a3=a))]
    out = pmap(pool, jobs)
    res["a3_sweep"] = dict(
        a3=a3s,
        open_sndr=[out[2 * i]["sndr"] for i in range(len(a3s))],
        open_hd3=[out[2 * i]["hd3"] for i in range(len(a3s))],
        closed_sndr=[out[2 * i + 1]["sndr"] for i in range(len(a3s))],
        closed_hd3=[out[2 * i + 1]["hd3"] for i in range(len(a3s))],
        hd3_theory_open=[m.hd3_open_theory(replace(BASE, a3=a), AMP) for a in a3s])

    # 3. SNDR vs phase noise ------------------------------------------------------
    pns = [-80, -85, -90, -95, -100, -105, -110, -115]
    jobs = []
    for L in pns:
        jobs += [("open", replace(BASE, pn_dbc=L)), ("closed", replace(BASE, pn_dbc=L))]
    out = pmap(pool, jobs)
    res["pn_sweep"] = dict(
        pn_dbc_at_1MHz=pns,
        open=[out[2 * i]["sndr"] for i in range(len(pns))],
        closed=[out[2 * i + 1]["sndr"] for i in range(len(pns))],
        theory_pn_only=[m.snr_phase_noise(replace(BASE, pn_dbc=L), AMP) for L in pns])

    # 4. phase-tap mismatch (open loop) ------------------------------------------
    mms = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    out = pmap(pool, [("open", replace(BASE, phase_mismatch=s)) for s in mms])
    # comparison: the same tap errors as a static (unshaped) error ~ sigma*LSB white
    q_shaped = AMP ** 2 / 2 / 10 ** (m.sqnr_first_order(BASE, AMP) / 10)
    unshaped = [10 * np.log10(AMP ** 2 / 2 / (q_shaped + (s * BASE.lsb) ** 2 / BASE.osr))
                if s > 0 else None for s in mms]
    res["mismatch_sweep"] = dict(sigma=mms, open=[o["sndr"] for o in out],
                                 if_unshaped=unshaped)

    # 5. default (realistic) point ------------------------------------------------
    out = pmap(pool, [("open", DEFAULT), ("closed", DEFAULT)])
    res["default_point"] = dict(open=out[0], closed=out[1])
    pool.close()

    # spectra for the figure
    spec = {}
    for name, f, p in [("open, ideal", m.vco_adc_open, BASE),
                       ("open, a3=0.03", m.vco_adc_open, replace(BASE, a3=0.03)),
                       ("closed, a3=0.03", m.vco_adc_closed, replace(BASE, a3=0.03))]:
        y, k = f(p, n=N, amp=AMP)
        r = m.spectrum_metrics(y, p.fs, p.bw, k)
        P = r["P"]
        spec[name] = (10 * np.log10(P / P.max() + 1e-30), r["sndr"])

    # 6. TDC ADC -----------------------------------------------------------------
    q0 = m.TDCParams()
    tdc = {}
    y, k, fin = m.tdc_sine(q0)
    tdc["ideal_sndr"] = m.spectrum_metrics(y, q0.fs, q0.fs / 2, k, window="rect")["sndr"]
    tdc["ideal_theory"] = m.sndr_ideal(q0.n_bits)
    qd = replace(q0, stage_sigma=0.05)
    dnl, inl = m.code_density(qd)
    tdc["dnl_std_at_5pct"] = float(dnl.std())
    tdc["dnl_max"] = float(np.abs(dnl).max())
    tdc["inl_max"] = float(np.abs(inl).max())
    tn = [0.1e-12, 0.3e-12, 1e-12, 3e-12, 10e-12]
    s_tn = []
    for t in tn:
        q = replace(q0, t_noise=t)
        y, k, _ = m.tdc_sine(q)
        s_tn.append(m.spectrum_metrics(y, q.fs, q.fs / 2, k, window="rect")["sndr"])
    th_tn = [-10 * np.log10(10 ** (-m.snr_time_noise(replace(q0, t_noise=t), 0.999) / 10)
                            + 10 ** (-tdc["ideal_sndr"] / 10)) for t in tn]
    tdc["time_noise"] = dict(sigma_ps=[t * 1e12 for t in tn], sndr=s_tn, theory=th_tn)
    fins = np.array([5e6, 20e6, 50e6, 100e6, 200e6, 245e6])
    ap = {}
    for sj in [1e-12, 3e-12, 10e-12]:
        s = []
        for f in fins:
            q = replace(q0, ap_jitter=sj)
            y, k, fr = m.tdc_sine(q, f_target=f)
            s.append(m.spectrum_metrics(y, q.fs, q.fs / 2, k, window="rect")["sndr"])
        th = [-10 * np.log10(10 ** (-m.snr_aperture(f, sj) / 10) + 10 ** (-tdc["ideal_sndr"] / 10))
              for f in fins]
        ap[f"{sj*1e12:.0f}ps"] = dict(sndr=s, theory_jitter_only=[m.snr_aperture(f, sj) for f in fins],
                                     theory_q_plus_jitter=th)
    tdc["aperture"] = dict(fin_MHz=(fins / 1e6).tolist(), curves=ap)
    sms = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3]
    s_sm = []
    for s in sms:
        vals = []
        for seed in range(4):
            q = replace(q0, stage_sigma=s, seed=10 + seed)
            y, k, _ = m.tdc_sine(q)
            vals.append(m.spectrum_metrics(y, q.fs, q.fs / 2, k, window="rect")["sndr"])
        s_sm.append(float(np.mean(vals)))
    tdc["stage_mismatch"] = dict(sigma=sms, sndr_mean4=s_sm)
    tdc["params"] = {k: v for k, v in q0.__dict__.items()}
    res["tdc"] = tdc

    # ------------------------------------------------------------------ figures
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    o = res["osr_sweep"]
    ax[0].semilogx(osrs, sq_open, "o-", color="C0", label="open loop (sim)")
    ax[0].semilogx(osrs, th1, "--", color="C0", label="1st-order theory (9 dB/oct)")
    ax[0].semilogx(osrs, sq_closed, "s-", color="C1", label="closed loop (sim)")
    ax[0].semilogx(osrs, th2, "--", color="C1", label="2nd-order theory (15 dB/oct)")
    ax[0].set_xticks(osrs)
    ax[0].set_xticklabels(osrs)
    ax[0].set_xlabel("OSR = fs / (2 BW), fs = 2 GS/s")
    ax[0].set_ylabel("SQNR (dB)")
    ax[0].set_title("Ideal VCO: quantization only, 16 phases, -0.9 dBFS")
    ax[0].legend(fontsize=8)
    a = res["a3_sweep"]
    ax[1].semilogx(a3s, a["open_sndr"], "o-", label="open loop SNDR")
    ax[1].semilogx(a3s, a["closed_sndr"], "s-", label="closed loop SNDR")
    ax[1].semilogx(a3s, [-h for h in a["hd3_theory_open"]], ":", color="C0",
                   label="open: -HD3 theory = -20log(a3 A^2/4)")
    ax[1].set_xlabel("Kvco cubic coefficient a3  (Kvco changes 3*a3 at full scale)")
    ax[1].set_ylabel("SNDR (dB)")
    ax[1].set_title("VCO nonlinearity, OSR 40 (BW 25 MHz)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_vco_osr_nonlinearity.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    pn = res["pn_sweep"]
    ax[0].plot(pns, pn["open"], "o-", label="open loop (sim)")
    ax[0].plot(pns, pn["closed"], "s-", label="closed loop (sim)")
    ax[0].plot(pns, pn["theory_pn_only"], "k--", label="phase-noise-only theory")
    ax[0].set_xlabel("VCO phase noise L(1 MHz) at f0 = 1 GHz (dBc/Hz)")
    ax[0].set_ylabel("SNDR (dB)")
    ax[0].set_title("Open loop: phase noise white; closed loop: loop-shaped")
    ax[0].legend(fontsize=8)
    ms = res["mismatch_sweep"]
    ax[1].plot([100 * s for s in mms], ms["open"], "o-", label="sim: tap errors (shaped)")
    ax[1].plot([100 * s for s in mms[1:]], ms["if_unshaped"][1:], "k--",
               label="if a white error of sigma*LSB rms were added")
    ax[1].set_xlabel("ring phase-tap mismatch sigma (% of one phase step)")
    ax[1].set_ylabel("SNDR (dB)")
    ax[1].set_title("Open loop: tap mismatch is 1st-order shaped (built-in DWA)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_vco_phase_noise_mismatch.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    f = np.arange(N // 2 + 1) * BASE.fs / N
    for i, (name, (P, s)) in enumerate(spec.items()):
        ax.semilogx(f[1:] / 1e6, P[1:] - 20 * i, lw=0.7, label=f"{name}: SNDR {s:.1f} dB (offset {-20*i} dB)")
    ax.axvline(BASE.bw / 1e6, color="k", ls=":", lw=1)
    ax.text(BASE.bw / 1e6 * 1.05, -10, "BW 25 MHz", fontsize=8)
    ax.set_xlabel("frequency (MHz)")
    ax.set_ylabel("dB rel. signal (Hann, 32768 pt)")
    ax.set_ylim(-200, 5)
    ax.set_xlim(f[1] / 1e6, BASE.fs / 2e6)
    ax.set_title("Output spectra (curves offset by 20 dB for clarity)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_vco_spectra.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    codes = np.arange(1, len(dnl) + 1)
    ax[0, 0].plot(codes, dnl, lw=0.8, label=f"DNL, std {dnl.std():.3f} LSB")
    ax[0, 0].plot(codes, inl, lw=1.2, label=f"INL (end-point), max {np.abs(inl).max():.2f} LSB")
    ax[0, 0].set_xlabel("code")
    ax[0, 0].set_ylabel("LSB")
    ax[0, 0].set_title("8-bit TDC, delay-stage mismatch 5% (code density)")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].semilogx(tdc["time_noise"]["sigma_ps"], s_tn, "o-", label="sim")
    ax[0, 1].semilogx(tdc["time_noise"]["sigma_ps"], th_tn, "k--", label="theory (q + noise)")
    ax[0, 1].set_xlabel("VTC + TDC rms time noise (ps), Tfs = 1.024 ns")
    ax[0, 1].set_ylabel("SNDR (dB)")
    ax[0, 1].set_title("Time noise vs SNDR, LSB = 4 ps")
    ax[0, 1].legend(fontsize=8)
    for i, (lab, c) in enumerate(ap.items()):
        ax[1, 0].plot(fins / 1e6, c["sndr"], "o-", color=f"C{i}", label=f"sim, jitter {lab}")
        ax[1, 0].plot(fins / 1e6, c["theory_q_plus_jitter"], "--", color=f"C{i}",
                      label=f"theory: 8-bit q + -20log(2 pi fin sigma)")
    ax[1, 0].set_ylim(30, 52)
    ax[1, 0].set_xlabel("input frequency (MHz), fs = 500 MS/s")
    ax[1, 0].set_ylabel("SNDR (dB)")
    ax[1, 0].set_title("Sampling-clock (aperture) jitter, full-scale sine")
    ax[1, 0].legend(fontsize=7, ncol=2)
    ax[1, 1].plot([100 * s for s in sms], s_sm, "o-")
    ax[1, 1].set_xlabel("delay-stage mismatch sigma (% of tau)")
    ax[1, 1].set_ylabel("SNDR (dB), mean of 4 seeds")
    ax[1, 1].set_title("Delay-line mismatch (not shaped in a Nyquist TDC)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_tdc.png"), dpi=120)
    plt.close(fig)

    res["runtime_s"] = time.time() - t0

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return round(float(o), 4)
        if isinstance(o, float):
            return round(o, 4)
        return o

    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(clean(res), fh, indent=1)
    print(f"done in {res['runtime_s']:.1f} s")
    print(json.dumps(clean({k: res[k] for k in ["osr_sweep", "default_point"]}), indent=1))


if __name__ == "__main__":
    main()
