"""Sweeps for the pipelined-SAR model. Writes results.json and fig_*.png.

Run from this folder:  python3 sweeps.py      (about 1 minute on 4 cores)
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
AMP = 0.995
BASE = m.PipSARParams()
# "realistic" estimates for a 28 nm, 12-b, 250 MS/s design (not measured):
#   RA gain error 5 % (open-loop dynamic amp over PVT), RA cubic 1 %, RA noise 60 uV,
#   kT/C of 1 pF differential = 91 uV, coarse comparator offset 3 mV (0.1 LSB1),
#   coarse comparator noise 0.5 mV, fine comparator offset 0.5 LSB2,
#   coarse DAC unit-cap mismatch 0.1 % (~16 fF MOM units, 1 pF total).
DEFAULT = replace(BASE, gain_err=0.05, ra_a3=0.01, ra_noise=60e-6, samp_noise=91e-6,
                  cmp1_offset=0.1, cmp1_noise=0.016, cmp2_offset=0.5,
                  dac1_mismatch=0.001, dither=True)


def job(args):
    p, cal = args
    r = m.run(p, amp=AMP, cal=cal)
    out = {k: r[k] for k in ("sndr", "snr", "sfdr", "hd3", "g_est", "over_frac")}
    if cal:
        out["track"] = r["track"][::256].tolist()
    return out


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return round(float(o), 4)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    t0 = time.time()
    res = {"defaults": dict(DEFAULT.__dict__), "amp": AMP, "n_fft": 2 ** 14,
           "n_cal": 2 ** 20, "n_total_bits": BASE.n_total,
           "ideal_theory": m.sndr_ideal(BASE.n_total)}
    pool = Pool(4)

    # 1. gain error ---------------------------------------------------------------
    eps = [0.001, 0.003, 0.01, 0.03, 0.1, 0.2]
    jobs = [(replace(BASE, gain_err=e), False) for e in eps]
    jobs += [(replace(BASE, gain_err=e, dither=True), True) for e in eps]
    jobs += [(replace(BASE, gain_err=-e), False) for e in eps]
    out = pool.map(job, jobs)
    ne = len(eps)
    res["gain_err"] = dict(
        eps=eps,
        nocal=[o["sndr"] for o in out[:ne]],
        nocal_negative=[o["sndr"] for o in out[2 * ne:]],
        cal=[o["sndr"] for o in out[ne:2 * ne]],
        cal_g_rel_err=[o["g_est"] / (BASE.gain * (1 + e)) - 1 for o, e in zip(out[ne:2 * ne], eps)],
        theory_nocal=[m.sndr_gain_error(BASE, AMP, e) for e in eps])

    # 2. coarse comparator offset ---------------------------------------------------
    offs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
    jobs = [(replace(BASE, cmp1_offset=o, redundancy=False), False) for o in offs]
    jobs += [(replace(BASE, cmp1_offset=o), False) for o in offs]
    jobs += [(replace(BASE, cmp1_offset=o, gain_err=0.03, dither=True), True) for o in offs]
    out = pool.map(job, jobs)
    no = len(offs)
    res["offset"] = dict(offset_lsb1=offs,
                         no_redundancy=[o["sndr"] for o in out[:no]],
                         redundancy=[o["sndr"] for o in out[no:2 * no]],
                         redundancy_dither_cal=[o["sndr"] for o in out[2 * no:]])

    # 3. RA noise ---------------------------------------------------------------------
    sig = [10e-6, 30e-6, 100e-6, 300e-6, 1000e-6]
    out = pool.map(job, [(replace(BASE, ra_noise=s), False) for s in sig])
    res["ra_noise"] = dict(sigma_uV=[s * 1e6 for s in sig], sndr=[o["sndr"] for o in out],
                           theory=[m.snr_with_noise(BASE, AMP, s) for s in sig])

    # 4. RA nonlinearity ------------------------------------------------------------
    a3s = [0.001, 0.003, 0.01, 0.03, 0.1]
    jobs = [(replace(BASE, ra_a3=a, gain_err=0.03, dither=True), True) for a in a3s]
    jobs += [(replace(BASE, ra_a3=a), False) for a in a3s]
    out = pool.map(job, jobs)
    res["ra_a3"] = dict(a3=a3s, cal_linear_gain=[o["sndr"] for o in out[:len(a3s)]],
                        nocal_no_gain_err=[o["sndr"] for o in out[len(a3s):]])

    # 5. coarse DAC mismatch (4 seeds) -------------------------------------------------
    mms = [0.0005, 0.001, 0.002, 0.005, 0.01]
    jobs = [(replace(BASE, dac1_mismatch=s, seed=20 + k), False) for s in mms for k in range(4)]
    out = pool.map(job, jobs)
    res["dac_mismatch"] = dict(sigma_unit=mms,
                               sndr_mean4=[float(np.mean([out[4 * i + k]["sndr"] for k in range(4)]))
                                           for i in range(len(mms))],
                               sndr_min4=[float(np.min([out[4 * i + k]["sndr"] for k in range(4)]))
                                          for i in range(len(mms))])

    # 6. error budget at the default point ---------------------------------------------
    steps = [
        ("ideal 12 b", replace(BASE), False),
        ("+ kT/C 91 uV", replace(BASE, samp_noise=91e-6), False),
        ("+ RA noise 60 uV", replace(BASE, ra_noise=60e-6), False),
        ("+ comparators", replace(BASE, cmp1_offset=0.1, cmp1_noise=0.016, cmp2_offset=0.5), False),
        ("+ RA gain err 5 %, no cal", replace(BASE, gain_err=0.05), False),
        ("+ RA gain err 5 %, LMS cal", replace(BASE, gain_err=0.05, dither=True), True),
        ("+ RA cubic 1 %, LMS cal", replace(BASE, ra_a3=0.01, dither=True), True),
        ("+ DAC mismatch 0.1 %", replace(BASE, dac1_mismatch=0.001), False),
        ("all, no cal", replace(DEFAULT, dither=False), False),
        ("all, LMS cal", DEFAULT, True),
    ]
    seeds = [20, 21, 22, 23]       # every row averaged over the same 4 seeds
    out = pool.map(job, [(replace(p, seed=sd), c) for _, p, c in steps for sd in seeds])
    res["budget"] = []
    for i, s in enumerate(steps):
        oo = out[len(seeds) * i:len(seeds) * (i + 1)]
        sn = float(np.mean([o["sndr"] for o in oo]))
        res["budget"].append(dict(case=s[0], sndr=sn, enob=m.enob(sn),
                                  sndr_min=float(min(o["sndr"] for o in oo)),
                                  sfdr=float(np.mean([o["sfdr"] for o in oo]))))
    pool.close()

    # convergence + spectra (serial)
    pc = replace(BASE, gain_err=0.05, dither=True)
    rc = m.run(pc, amp=AMP, cal=True)
    track = rc["track"]
    rn = m.run(replace(DEFAULT, dither=False, seed=20), amp=AMP)
    rcd = m.run(replace(DEFAULT, seed=20), amp=AMP, cal=True)
    res["convergence"] = dict(g_final_rel_err=float(track[-1] / (pc.gain * 1.05) - 1),
                              rms_rel_err_last_2e18=float(np.sqrt(np.mean(
                                  (track[-2 ** 18:] / (pc.gain * 1.05) - 1) ** 2))),
                              time_constant_last_stage_samples=2 ** 18)

    # ------------------------------------------------------------------ figures
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    g = res["gain_err"]
    ax[0].semilogx([100 * e for e in eps], g["nocal"], "o-", label="no cal (+eps)")
    ax[0].semilogx([100 * e for e in eps], g["nocal_negative"], "x:", label="no cal (-eps)")
    ax[0].semilogx([100 * e for e in eps], g["theory_nocal"], "k--", label="theory: eps*LSB1/sqrt(12)")
    ax[0].semilogx([100 * e for e in eps], g["cal"], "s-", label="PN dither + LMS cal")
    ax[0].axhline(m.sndr_ideal(12), color="gray", lw=0.8)
    ax[0].set_xlabel("RA gain error |eps| (%)")
    ax[0].set_ylabel("SNDR (dB)")
    ax[0].set_title("Inter-stage gain error, 12 b (6 + 7 - 1), redundancy on")
    ax[0].legend(fontsize=8)
    o = res["offset"]
    ax[1].plot(offs, o["no_redundancy"], "o-", label="no redundancy (G = 64)")
    ax[1].plot(offs, o["redundancy"], "s-", label="1-bit redundancy (G = 32)")
    ax[1].plot(offs, o["redundancy_dither_cal"], "^-", label="redundancy + 0.25 LSB1 dither + cal")
    ax[1].axvline(0.5, color="C1", ls=":", lw=1)
    ax[1].axvline(0.25, color="C2", ls=":", lw=1)
    ax[1].set_xlabel("coarse comparator offset (coarse LSBs; 1 LSB1 = 31 mV at 2 Vppd)")
    ax[1].set_ylabel("SNDR (dB)")
    ax[1].set_title("Redundancy absorbs coarse decision errors")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_gain_offset.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    rn_ = res["ra_noise"]
    ax[0].semilogx(rn_["sigma_uV"], rn_["sndr"], "o-", label="sim")
    ax[0].semilogx(rn_["sigma_uV"], rn_["theory"], "k--", label="theory: q^2/12 + sigma^2")
    ax[0].set_xlabel("RA input-referred noise (uV rms, FS 2 Vppd)")
    ax[0].set_ylabel("SNDR (dB)")
    ax[0].set_title("RA noise (12-b LSB = 488 uV)")
    ax[0].legend(fontsize=8)
    a = res["ra_a3"]
    ax[1].semilogx(a3s, a["nocal_no_gain_err"], "o-", label="no cal, no linear gain error")
    ax[1].semilogx(a3s, a["cal_linear_gain"], "s-", label="3 % gain err + linear LMS cal")
    ax[1].set_xlabel("RA cubic coefficient a3 (z = u - a3 u^3, u in fine FS)")
    ax[1].set_ylabel("SNDR (dB)")
    ax[1].set_title("RA cubic: small effect (residue uses half swing)")
    ax[1].legend(fontsize=8)
    dm = res["dac_mismatch"]
    ax[2].semilogx([100 * s for s in mms], dm["sndr_mean4"], "o-", label="mean of 4 seeds")
    ax[2].semilogx([100 * s for s in mms], dm["sndr_min4"], "v:", label="worst of 4 seeds")
    ax[2].set_xlabel("coarse DAC unit-cap mismatch sigma (%)")
    ax[2].set_ylabel("SNDR (dB)")
    ax[2].set_title("Coarse DAC mismatch (not calibrated here)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_noise_nonlin_dac.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    nn = np.arange(len(track))
    ax[0].semilogy(nn[::64] / 1e6, np.abs(track[::64] / (pc.gain * 1.05) - 1) + 1e-7)
    ax[0].axhline(1e-3, color="k", ls=":", lw=1)
    for edge in (2 ** 16, 2 ** 18):
        ax[0].axvline(edge / 1e6, color="gray", ls="--", lw=0.8)
    ax[0].set_xlabel("sample (millions); mu = 2^-10, 2^-14, 2^-18 (dashed: shifts)")
    ax[0].set_ylabel("|G_est / G_actual - 1|")
    ax[0].set_title("LMS gain estimate, actual gain error +5 %")
    nfft = 2 ** 14
    f = np.arange(nfft // 2 + 1) * BASE.fs / nfft / 1e6
    for j, (r, lab, c) in enumerate([(rn, "all errors, no cal", "C3"), (rcd, "all errors, LMS cal", "C2")]):
        P = r["P"]
        a_ = ax[1 + j]
        a_.plot(f, 10 * np.log10(P / P.max() + 1e-30), lw=0.5, color=c)
        a_.set_ylim(-140, 5)
        a_.set_xlabel("frequency (MHz), fs = 250 MS/s")
        a_.set_ylabel("dB rel. signal (16384 pt)")
        a_.set_title(f"{lab} (seed 20)\nSNDR {r['sndr']:.1f} dB, SFDR {r['sfdr']:.1f} dB", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_cal_spectrum.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    b = res["budget"]
    ax.barh([x["case"] for x in b][::-1], [x["sndr"] for x in b][::-1], color="C0")
    for i, x in enumerate(b[::-1]):
        ax.text(x["sndr"] + 0.3, i, f"{x['sndr']:.1f} dB / {x['enob']:.2f} b", va="center", fontsize=8)
    ax.set_xlim(50, 80)
    ax.set_xlabel("SNDR (dB), mean of 4 seeds; each row adds one effect to the ideal ADC")
    ax.set_title("Error budget, 12 b 250 MS/s Pip-SAR, -0.04 dBFS, fin = 54 MHz")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_budget.png"), dpi=120)
    plt.close(fig)

    res["runtime_s"] = time.time() - t0
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(clean(res), fh, indent=1)
    print(f"done in {res['runtime_s']:.1f} s")
    print(json.dumps(clean(res["budget"]), indent=1))


if __name__ == "__main__":
    main()
