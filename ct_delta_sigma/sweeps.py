"""Sweeps for the CT delta-sigma model. Writes results.json and fig_*.png.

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
import matplotlib.ticker  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as m

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = m.CTDSMParams()
A6 = 10 ** (-6 / 20)          # -6 dBFS
# "realistic" estimates (not measured): first-integrator op amp GBW = 3 fs, DC gain
# 40 dB, DAC clock jitter 0.3 ps rms, actual ELD 0.3 Ts vs 0.25 Ts designed,
# comparator regeneration tau 10 ps; RC assumed tuned (rc_var = 0).
DEFAULT = replace(BASE, gbw=3 * BASE.fs, a0=100.0, jitter=0.3e-12, eld=0.3, tau_regen=10e-12)


def job(args):
    p, amp = args
    r = m.measure_avg(p, amp=amp)
    return dict(sndr=r["sndr"], xmax=r["xmax"], overload=r["overload"])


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
    d0 = m.design_ciff(BASE)
    res = {"defaults": dict(DEFAULT.__dict__), "osr": BASE.osr,
           "design": dict(c=d0["c"].tolist(), k0=d0["k0"], g=d0["g"],
                          ntf_num=d0["num"].tolist(), ntf_den=d0["den"].tolist(),
                          fit_residual=d0["fit_residual"])}
    pool = Pool(4)
    J = []          # (key, params, amp)

    osrs = [8, 12, 16, 24, 32, 48, 64]
    for o in osrs:
        J.append((("osr", o), replace(BASE, bw=BASE.fs / (2 * o)), A6))
    amps_db = [-20, -12, -8, -6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5]
    for dl in (-0.2, 0.0, 0.2):
        for a in amps_db:
            J.append((("amp", dl, a), replace(BASE, rc_var=dl), 10 ** (a / 20)))
    rcs = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
    for dl in rcs:
        J.append((("rc", dl), replace(BASE, rc_var=dl), A6))
    elds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for e in elds:
        J.append((("eld_none", e), replace(BASE, eld_design=0.0, eld=e), A6))
        J.append((("eld_fixed", e), replace(BASE, eld_design=0.25, eld=e), A6))
        J.append((("eld_match", e), replace(BASE, eld_design=e, eld=e), A6))
    gbws = [0.3, 0.5, 1, 2, 3, 5, 10]
    for g in gbws:
        J.append((("gbw", g), replace(BASE, gbw=g * BASE.fs), A6))
    a0s = [10, 20, 50, 100, 300, 1000, 10000]
    for a in a0s:
        J.append((("a0", a), replace(BASE, a0=float(a)), A6))
    taus = [5, 10, 15, 20, 25, 30, 40]
    for t in taus:
        J.append((("meta", t), replace(BASE, tau_regen=t * 1e-12), A6))
    budget = [("ideal (design)", BASE),
              ("+ GBW 3 fs", replace(BASE, gbw=3 * BASE.fs)),
              ("+ A0 40 dB", replace(BASE, a0=100.0)),
              ("+ ELD 0.30 vs 0.25 design", replace(BASE, eld=0.3)),
              ("+ jitter 0.3 ps", replace(BASE, jitter=0.3e-12)),
              ("+ tau_regen 10 ps", replace(BASE, tau_regen=10e-12)),
              ("all (estimate)", DEFAULT),
              ("all, RC -20 %", replace(DEFAULT, rc_var=-0.2)),
              ("all, RC +20 %", replace(DEFAULT, rc_var=0.2))]
    for name, p in budget:
        J.append((("budget", name), p, A6))

    out = pool.map(job, [(p, a) for _, p, a in J])
    pool.close()
    R = {key: o for (key, _, _), o in zip(J, out)}

    res["osr_sweep"] = dict(
        osr=osrs, sndr=[R[("osr", o)]["sndr"] for o in osrs],
        theory=[m.sqnr_theory(*m.synthesize_ntf(3, o, BASE.hinf, True)[:2], o, BASE.nlev, A6)
                for o in osrs])
    res["amp_sweep"] = {f"rc_{dl:+.1f}": dict(
        amp_dbfs=amps_db, sndr=[R[("amp", dl, a)]["sndr"] for a in amps_db],
        overload=[R[("amp", dl, a)]["overload"] for a in amps_db]) for dl in (-0.2, 0.0, 0.2)}
    for k, v in res["amp_sweep"].items():
        i = int(np.argmax(v["sndr"]))
        v["peak_sndr"] = v["sndr"][i]
        v["amp_at_peak_dbfs"] = amps_db[i]
    th_amp = [m.sqnr_theory(d0["num"], d0["den"], BASE.osr, BASE.nlev, 10 ** (a / 20)) for a in amps_db]
    res["amp_sweep"]["theory_linear"] = th_amp
    res["rc_sweep"] = dict(rc_var=rcs, sndr=[R[("rc", x)]["sndr"] for x in rcs],
                           xmax=[R[("rc", x)]["xmax"] for x in rcs])
    res["eld_sweep"] = dict(eld=elds, designed_for_0=[R[("eld_none", e)]["sndr"] for e in elds],
                            designed_for_0p25=[R[("eld_fixed", e)]["sndr"] for e in elds],
                            designed_matched=[R[("eld_match", e)]["sndr"] for e in elds])
    res["gbw_sweep"] = dict(gbw_over_fs=gbws, sndr=[R[("gbw", g)]["sndr"] for g in gbws])
    res["a0_sweep"] = dict(a0=a0s, sndr=[R[("a0", a)]["sndr"] for a in a0s])
    res["meta_sweep"] = dict(tau_ps=taus, sndr=[R[("meta", t)]["sndr"] for t in taus],
                             p_meta_theory=[float(np.exp(-0.25 / (t * 1e-12 * BASE.fs))) for t in taus])
    res["budget"] = [dict(case=n, sndr=R[("budget", n)]["sndr"],
                          enob=(R[("budget", n)]["sndr"] - 1.76) / 6.02) for n, _ in budget]

    # jitter: single frequency so the theory can use the same output sequence
    jit = [0.03e-12, 0.1e-12, 0.3e-12, 1e-12, 3e-12]
    js, jt = [], []
    for j in jit:
        p = replace(BASE, jitter=j)
        r = m.measure(p, amp=A6)
        js.append(r["sndr"])
        q = 10 ** (-m.measure(BASE, amp=A6)["sndr"] / 10)
        jt.append(-10 * np.log10(q + 10 ** (-m.snr_jitter_theory(p, r["v"], A6) / 10)))
    res["jitter_sweep"] = dict(jitter_ps=[j * 1e12 for j in jit], sndr=js,
                               theory_q_plus_jitter=jt)

    # NTF shapes vs RC variation, spectrum
    w = np.logspace(-3, np.log10(np.pi), 600)
    ntfs = {dl: np.abs(m.ntf_actual(replace(BASE, rc_var=dl), d0, w)) for dl in (-0.3, 0.0, 0.3)}
    res["ntf_peak_vs_rc"] = {f"{dl:+.1f}": float(ntfs[dl].max()) for dl in ntfs}
    rs = m.measure(BASE, amp=10 ** (-2 / 20))
    rd = m.measure(DEFAULT, amp=A6)

    # ------------------------------------------------------------------ figures
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fs = BASE.fs
    n = 2 ** 15
    f = np.arange(n // 2 + 1) * fs / n
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    P = rs["P"]
    ax[0].semilogx(f[1:] / 1e6, 10 * np.log10(P[1:] / P.max() + 1e-30), lw=0.5, color="C0",
                   label=f"ideal, -2 dBFS: SQNR {rs['sndr']:.1f} dB")
    P2 = rd["P"]
    ax[0].semilogx(f[1:] / 1e6, 10 * np.log10(P2[1:] / P2.max() + 1e-30) - 40, lw=0.5, color="C3",
                   label=f"estimated non-idealities, -6 dBFS: {rd['sndr']:.1f} dB (offset -40 dB)")
    ax[0].axvline(BASE.bw / 1e6, color="k", ls=":", lw=1)
    ax[0].set_xlim(f[1] / 1e6, fs / 2e6)
    ax[0].set_ylim(-220, 5)
    ax[0].set_xlabel("frequency (MHz), fs = 1.6 GS/s, BW = 50 MHz")
    ax[0].set_ylabel("dB rel. signal (Hann, 32768 pt)")
    ax[0].set_title("Output spectra")
    ax[0].legend(fontsize=8, loc="lower right")
    for dl, c in zip((-0.3, 0.0, 0.3), ("C2", "k", "C3")):
        ax[1].semilogx(w / (2 * np.pi) * fs / 1e6, 20 * np.log10(ntfs[dl]), color=c,
                       label=f"RC gain {dl:+.0%}: peak |NTF| = {ntfs[dl].max():.2f}")
    ax[1].axvline(BASE.bw / 1e6, color="k", ls=":", lw=1)
    ax[1].set_xlabel("frequency (MHz)")
    ax[1].set_ylabel("|NTF| (dB)")
    ax[1].set_ylim(-100, 12)
    ax[1].set_title("NTF of the actual CT loop (3rd order, Hinf 2, opt. zero)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_spectrum_ntf.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    o = res["osr_sweep"]
    ax[0].semilogx(osrs, o["sndr"], "o-", label="sim (CT, 4-bit)")
    ax[0].semilogx(osrs, o["theory"], "k--", label="theory: Delta^2/12 x int|NTF|^2")
    ax[0].set_xticks(osrs)
    ax[0].set_xticklabels(osrs)
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xlabel("OSR (NTF redesigned each point)")
    ax[0].set_ylabel("SQNR (dB), -6 dBFS")
    ax[0].set_title("SQNR vs OSR (~21 dB/octave)")
    ax[0].legend(fontsize=8)
    for k, c in zip(("rc_-0.2", "rc_+0.0", "rc_+0.2"), ("C2", "C0", "C3")):
        v = res["amp_sweep"][k]
        ax[1].plot(amps_db, v["sndr"], "o-", color=c, ms=4,
                   label=f"RC gain {k[3:]}: peak {v['peak_sndr']:.1f} dB at {v['amp_at_peak_dbfs']} dBFS")
    ax[1].plot(amps_db, th_amp, "k--", lw=1, label="linear theory (nominal)")
    ax[1].set_xlabel("input amplitude (dBFS, 0 dBFS = DAC full scale)")
    ax[1].set_ylabel("SQNR (dB)")
    ax[1].set_ylim(0, 95)
    ax[1].set_title("Amplitude sweep: max stable amplitude")
    ax[1].legend(fontsize=7, loc="lower left")
    ax[2].plot([100 * x for x in rcs], res["rc_sweep"]["sndr"], "o-")
    ax[2].set_xlabel("integrator gain (1/RC) change (%)")
    ax[2].set_ylabel("SQNR (dB), -6 dBFS")
    ax[2].set_title("RC time-constant variation")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_osr_amp_rc.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    e = res["eld_sweep"]
    ax[0, 0].plot(elds, e["designed_for_0"], "o-", label="designed for ELD = 0 (no k0)")
    ax[0, 0].plot(elds, e["designed_for_0p25"], "s-", label="designed for 0.25 Ts (k0 path)")
    ax[0, 0].plot(elds, e["designed_matched"], "^-", label="redesigned for each ELD")
    ax[0, 0].set_ylim(0, 90)
    ax[0, 0].set_xlabel("actual excess loop delay (fraction of Ts = 625 ps)")
    ax[0, 0].set_ylabel("SQNR (dB), -6 dBFS")
    ax[0, 0].set_title("Excess loop delay and its compensation (drop = unstable)")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].semilogx(gbws, res["gbw_sweep"]["sndr"], "o-", label="GBW sweep (A0 = inf)")
    ax2 = ax[0, 1].twiny()
    ax2.semilogx(a0s, res["a0_sweep"]["sndr"], "s-", color="C1", label="A0 sweep (GBW = inf)")
    ax[0, 1].set_xlabel("op-amp GBW / fs (all three integrators)")
    ax2.set_xlabel("op-amp DC gain A0 (V/V)", color="C1")
    ax[0, 1].set_ylabel("SQNR (dB), -6 dBFS")
    ax[0, 1].set_title("Integrator op amp: finite GBW and DC gain", pad=28)
    h1, l1 = ax[0, 1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[0, 1].legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
    jj = res["jitter_sweep"]
    ax[1, 0].semilogx(jj["jitter_ps"], jj["sndr"], "o-", label="sim")
    ax[1, 0].semilogx(jj["jitter_ps"], jj["theory_q_plus_jitter"], "k--",
                      label="theory: var(dv) (sigma fs)^2 / OSR")
    ax[1, 0].set_xlabel("DAC clock jitter (ps rms)")
    ax[1, 0].set_ylabel("SNDR (dB), -6 dBFS")
    ax[1, 0].set_title("NRZ DAC clock jitter")
    ax[1, 0].legend(fontsize=8)
    mm = res["meta_sweep"]
    ax[1, 1].plot(taus, mm["sndr"], "o-")
    ax[1, 1].set_xlabel("comparator regeneration tau (ps); retiming window = ELD = 156 ps")
    ax[1, 1].set_ylabel("SNDR (dB), -6 dBFS")
    ax[1, 1].set_title("Quantizer metastability (unresolved decisions)")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_nonidealities.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    b = res["budget"]
    ax.barh([x["case"] for x in b][::-1], [x["sndr"] for x in b][::-1], color="C0")
    for i, x in enumerate(b[::-1]):
        ax.text(x["sndr"] + 0.3, i, f"{x['sndr']:.1f} dB / {x['enob']:.2f} b", va="center", fontsize=8)
    ax.set_xlim(50, 85)
    ax.set_xlabel("SNDR (dB) at -6 dBFS, mean over 3 input tones")
    ax.set_title("Error budget, 3rd-order CIFF, 4 b, OSR 16, BW 50 MHz")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_budget.png"), dpi=120)
    plt.close(fig)

    res["runtime_s"] = time.time() - t0
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(clean(res), fh, indent=1)
    print(f"done in {res['runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
