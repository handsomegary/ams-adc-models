"""Parameter sweeps for the TI-SAR / PAM4 behavioral model.

Run:  python3 sweeps.py            (writes results.json and figs/*.png)
      python3 sweeps.py --quick    (fewer dies/symbols, for a fast check)
Uses 4 worker processes for the PAM4 runs.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ti_sar_model as tm

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")

# palette (fixed order, validated default categorical slots) and text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KP4_BER = 2.4e-4  # pre-FEC BER limit commonly quoted for RS(544,514) "KP4" FEC

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False,
})

NOM_SLICE = tm.SliceParams()
NOM_TI = tm.TIParams()


def ti_params(slice_kw=None, **kw):
    sp = replace(NOM_SLICE, **(slice_kw or {}))
    return replace(NOM_TI, slice=sp, **kw)


IDEAL_SLICE_KW = dict(comp_offset_sigma=0.0, comp_noise_sigma=0.0, dac_unit_sigma=0.0,
                      c_sample=0.0, tau=0.0)
IDEAL_TI_KW = dict(os_sigma=0.0, gain_sigma=0.0, skew_sigma=0.0, jitter_sigma=0.0,
                   fe_noise_sigma=0.0)


# ----------------------------------------------------------------------------
# (a) single slice vs comparator offset / noise
# ----------------------------------------------------------------------------
def sweep_slice(n_dies):
    fs_slice = NOM_TI.fs_slice
    out = {}
    os_vals = [0, 0.5, 1, 2, 3, 4, 6, 8]          # mV
    nz_vals = [0, 0.5, 1, 1.5, 2, 3, 4]           # mV
    for nb in (6, 7):
        for name, vals, key in (("offset", os_vals, "comp_offset_sigma"),
                                ("noise", nz_vals, "comp_noise_sigma")):
            med, p10 = [], []
            for v in vals:
                sp = replace(NOM_SLICE, nbits=nb, **{key: v * 1e-3})
                s = [tm.sine_test_slice(tm.SARSlice(sp, fs_slice, seed=d), seed=100 + d)["sndr_db"]
                     for d in range(n_dies)]
                med.append(float(np.median(s)))
                p10.append(float(np.percentile(s, 10)))
            out[f"{name}_N{nb}"] = {"x_mV": vals, "sndr_median": med, "sndr_p10": p10}
    out["note"] = ("Slice alone at fs_slice=%.4g GS/s, fin~0.49*fs_slice, -1 dBFS, other "
                   "parameters nominal, %d random dies per point" % (fs_slice / 1e9, n_dies))
    return out


def plot_slice(r):
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    for ax, name, lab in ((axs[0], "offset", "Comparator offset σ per comparator (mV)"),
                          (axs[1], "noise", "Comparator input noise σ (mV rms)")):
        for i, nb in enumerate((6, 7)):
            d = r[f"{name}_N{nb}"]
            ax.plot(d["x_mV"], d["sndr_median"], "-o", color=C[i], label=f"{nb}-bit median")
            ax.plot(d["x_mV"], d["sndr_p10"], "--", color=C[i], lw=1.2,
                    label=f"{nb}-bit 10th pct.")
        ax.axhline(31, color=INK2, lw=1, ls=":")
        ax.text(0.02, 30.7, "31 dB target", ha="left", va="top", color=INK2, fontsize=8,
                transform=ax.get_yaxis_transform())
        ax.set_xlabel(lab)
    axs[0].set_ylabel("Slice SNDR at Nyquist (dB)")
    axs[0].legend(fontsize=8, loc="upper right")
    lsb6 = NOM_SLICE.vfs / 64 * 1e3
    axs[0].set_title(f"(a) vs comparator offset  (6-bit LSB = {lsb6:.1f} mV)", fontsize=9, loc="left")
    axs[1].set_title("(a) vs comparator noise", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "a_slice_offset_noise.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
# (b) metastability
# ----------------------------------------------------------------------------
def sweep_meta(n_samp):
    p = NOM_SLICE
    out = {"slack_over_tau": [], "zeros": {}, "midcode": {}}
    slacks = np.arange(2, 33.5, 1.5)
    rng0 = np.random.default_rng(5)
    die = tm.draw_slice_die(p, np.random.default_rng(0), 1)
    vin = rng0.uniform(-0.5 * p.vfs, 0.5 * p.vfs, n_samp)
    # reference: unlimited time, same noise draws (same seed)
    ref = tm.sar_convert(vin, replace(p, tau=0.0), die["weights"][0], die["comp_os"][0],
                         np.random.default_rng(11), 1.0, return_info=True)[1]["code"]
    for mode in ("zeros", "midcode"):
        pm = replace(p, meta_mode=mode)
        to, big = [], []
        for sl in slacks:
            t_av = p.nbits * p.t_bit + sl * p.tau
            _, info = tm.sar_convert(vin, pm, die["weights"][0], die["comp_os"][0],
                                     np.random.default_rng(11), t_av, return_info=True)
            to.append(float(np.mean(info["timeout_bit"] >= 0)))
            big.append(float(np.mean(np.abs(info["code"] - ref) >= 2)))
        out[mode] = {"timeout_rate": to, "err_ge2lsb_rate": big}
    out["slack_over_tau"] = slacks.tolist()
    out["analytic"] = tm.meta_rate_analytic(p, slacks * p.tau).tolist()

    def mean_extra(sp):
        dd = tm.draw_slice_die(sp, np.random.default_rng(0), 1)
        _, inf = tm.sar_convert(vin[:400_000], sp, dd["weights"][0], dd["comp_os"][0],
                                np.random.default_rng(12), 1.0, return_info=True)
        return float(np.mean(inf["t_cum"]) - sp.nbits * sp.t_bit)
    e6 = mean_extra(p)
    out["mean_extra_regen_time_ps_N6"] = e6 * 1e12
    out["analytic_shifted"] = tm.meta_rate_analytic(p, slacks * p.tau - e6).tolist()
    ops = {}
    for m in (64, 48):
        for nb in (6, 7):
            sp = replace(p, nbits=nb)
            fsl = 56e9 / m
            e = mean_extra(sp)
            ops[f"M{m}_N{nb}"] = {
                "fs_slice_GHz": fsl / 1e9,
                "t_avail_ps": sp.t_avail(fsl) * 1e12,
                "slack_ps": tm.nominal_slack(sp, fsl) * 1e12,
                "slack_over_tau": tm.nominal_slack(sp, fsl) / sp.tau,
                "mean_extra_regen_ps": e * 1e12,
                "analytic_rate": float(tm.meta_rate_analytic(sp, tm.nominal_slack(sp, fsl))),
                "analytic_rate_shifted": float(tm.meta_rate_analytic(sp, tm.nominal_slack(sp, fsl) - e)),
            }
    out["operating_points"] = ops
    out["n_samples"] = n_samp
    out["note"] = ("6-bit slice, uniform full-scale input, nominal offsets/noise; available "
                   "time = N*t_bit + slack. 'err>=2LSB' compares with an unlimited-time "
                   "conversion using identical noise draws.")
    return out


def plot_meta(r):
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    x = np.array(r["slack_over_tau"])
    floor = 1.0 / r["n_samples"]
    def pos(v):
        v = np.array(v, float)
        return np.where(v > 0, v, np.nan)
    ax.semilogy(x, pos(r["zeros"]["timeout_rate"]), "o-", color=C[0], label="timeout rate (sim)")
    ax.semilogy(x, pos(r["zeros"]["err_ge2lsb_rate"]), "s-", color=C[1],
                label="|error| ≥ 2 LSB, forced-zeros")
    ax.semilogy(x, pos(r["midcode"]["err_ge2lsb_rate"]), "^-", color=C[2],
                label="|error| ≥ 2 LSB, mid-code (detector)")
    xa = np.linspace(0, 36, 200)
    ax.semilogy(xa, tm.meta_rate_analytic(NOM_SLICE, xa * NOM_SLICE.tau), ":", color=INK2, lw=1.4,
                label="analytic single-event approx.")
    e = r["mean_extra_regen_time_ps_N6"] * 1e-12
    ax.semilogy(xa, tm.meta_rate_analytic(NOM_SLICE, xa * NOM_SLICE.tau - e), "--", color=INK2, lw=1.2,
                label="same, minus mean regen. time of other bits (%.0f ps)" % (e * 1e12))
    ax.axhline(floor, color=GRID, lw=1)
    ax.text(0.5, floor * 1.3, "1 event in the run", color=INK2, fontsize=7)
    for k, lab in (("M64_N6", "nominal 64×0.875 GS/s"), ("M48_N6", "48×1.167 GS/s")):
        s = r["operating_points"][k]["slack_over_tau"]
        ax.axvline(s, color=C[5], lw=0.8, ls="--")
        ax.text(s - 0.3, 1e-14, lab, rotation=90, color=INK, fontsize=7, ha="right", va="bottom")
    ax.set_xlim(0, 36)
    ax.set_ylim(1e-15, 1.5)
    ax.set_xlabel("Conversion-time slack / τ   (slack = T_avail − N·t_bit)")
    ax.set_ylabel("Rate per conversion")
    ax.set_title("(b) Metastability (6-bit slice, τ = %.0f ps, t_bit = %.0f ps)"
                 % (NOM_SLICE.tau * 1e12, NOM_SLICE.t_bit * 1e12), fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "b_metastability.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
# (c) TI SNDR vs skew
# ----------------------------------------------------------------------------
def sweep_skew(n_dies):
    sk = [0, 25, 50, 75, 100, 150, 200, 250, 300, 400]
    res = {"skew_fs": sk, "skew_only": [], "nominal_other": [], "nominal_other_p10": []}
    fin = None
    for s in sk:
        a, b = [], []
        for d in range(n_dies):
            p1 = ti_params(dict(IDEAL_SLICE_KW, quantize=False), **dict(IDEAL_TI_KW, skew_sigma=s * 1e-15))
            r1 = tm.sine_test_ti(tm.TIADC(p1, seed=d), seed=200 + d)
            fin = r1["fin_hz"]
            a.append(r1["sndr_db"] if s > 0 else np.inf)
            p2 = ti_params(None, skew_sigma=s * 1e-15)
            b.append(tm.sine_test_ti(tm.TIADC(p2, seed=d), seed=200 + d)["sndr_db"])
        res["skew_only"].append(float(np.median(a)) if s > 0 else None)
        res["nominal_other"].append(float(np.median(b)))
        res["nominal_other_p10"].append(float(np.percentile(b, 10)))
    res["fin_hz"] = fin
    res["analytic"] = [float(tm.sndr_skew_analytic(fin, s * 1e-15)) if s > 0 else None for s in sk]
    # skew sigma for 31 dB
    def cross(xs, ys, level=31.0):
        xs, ys = np.array(xs, float), np.array(ys, float)
        if ys[0] < level:
            return None
        for i in range(1, len(xs)):
            if ys[i] < level:
                return float(xs[i - 1] + (ys[i - 1] - level) * (xs[i] - xs[i - 1]) / (ys[i - 1] - ys[i]))
        return float(xs[-1])
    res["skew_for_31dB_skew_only_analytic_fs"] = float(10 ** (-31 / 20) / (2 * np.pi * fin) * 1e15)
    res["skew_for_31dB_nominal_other_median_fs"] = cross(sk, res["nominal_other"])
    res["note"] = "fin ~0.49*56 GS/s, -1 dBFS at ADC input, %d dies (median)" % n_dies
    return res


def plot_skew(r):
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    sk = np.array(r["skew_fs"], float)
    m = sk > 0
    ax.plot(sk[m], np.array(r["skew_only"], dtype=float)[m], "o", color=C[0], label="sim: skew only (no quantization)")
    xa = np.linspace(20, 420, 200)
    ax.plot(xa, tm.sndr_skew_analytic(r["fin_hz"], xa * 1e-15), "-", color=C[0], lw=1.2,
            label="analytic −20log10(2π f_in σ_t)")
    ax.plot(sk, r["nominal_other"], "s-", color=C[1], label="sim: skew + all nominal impairments (median)")
    ax.plot(sk, r["nominal_other_p10"], "--", color=C[1], lw=1.2, label="same, 10th percentile die")
    ax.axhline(31, color=INK2, lw=1, ls=":")
    ax.text(415, 31.3, "31 dB target", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.set_xlabel("Timing-skew σ between slices (fs rms)")
    ax.set_ylabel("TI-ADC SNDR at f_in = %.1f GHz (dB)" % (r["fin_hz"] / 1e9))
    ax.set_title("(c) 64×0.875 GS/s TI array, SNDR at Nyquist vs skew", fontsize=9, loc="left")
    ax.set_xlim(0, 420)
    ax.set_ylim(15, 45)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "c_ti_skew.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
# (d) PAM4 link
# ----------------------------------------------------------------------------
def _pam4_job(job):
    tag, ti_kw, slice_kw, loss, link_kw, n_sym = job
    lp = replace(tm.LinkParams(), n_sym=n_sym, **(link_kw or {}))
    cp = tm.ChannelParams(loss_db=loss)
    if ti_kw == "ideal":
        r = tm.pam4_link(None, cp, lp, seed=7)
        enob = None
    else:
        p = ti_params(slice_kw, **(ti_kw or {}))
        adc = tm.TIADC(p, seed=0)
        r = tm.pam4_link(adc, cp, lp, seed=7)
        enob = tm.sine_test_ti(adc, seed=300)["enob"]
    r = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()}
    r.pop("ffe", None)
    r.update({"tag": tag, "loss_db": loss, "enob_nyq": enob})
    return r


def pam4_jobs(n_sym):
    jobs = []
    losses = (10, 20, 30)
    for nb in (4, 5, 6, 7, 8):
        for L in losses:
            jobs.append((f"enob_N{nb}", None, {"nbits": nb}, L, None, n_sym))
    for nz in (0.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0):
        for L in losses:
            jobs.append((f"enob_noise{nz:g}mV", None, {"comp_noise_sigma": nz * 1e-3}, L, None, n_sym))
    for s in (50, 100, 150, 200, 300, 400):
        for L in losses:
            jobs.append((f"skew_{s}fs", {"skew_sigma": s * 1e-15}, None, L, None, n_sym))
    for L in (10, 15, 20, 25, 30, 35):
        jobs.append(("loss_nominal", None, None, L, None, n_sym))
        jobs.append(("loss_idealADC", "ideal", None, L, None, n_sym))
    for L in (20, 30):
        jobs.append(("M48_N6", {"m": 48}, None, L, None, n_sym))
        jobs.append(("M48_N7", {"m": 48}, {"nbits": 7}, L, None, n_sym))
        jobs.append(("M48_N7_midcode", {"m": 48}, {"nbits": 7, "meta_mode": "midcode"}, L, None, n_sym))
    for L in (30, 35):
        jobs.append(("eq_ffe2+8_noDFE", None, None, L, {"dfe_taps": 0}, n_sym))
        jobs.append(("eq_ffe4+24_DFE1", None, None, L, {"ffe_pre": 4, "ffe_post": 24}, n_sym))
        jobs.append(("eq_noCTLE", None, None, L, {"ctle_peak_db": 0.0}, n_sym))
    return jobs


def snr_for_ber(ber):
    lo, hi = 1.0, 1e5
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if tm.pam4_ber_from_snr(mid) > ber:
            lo = mid
        else:
            hi = mid
    return 10 * np.log10(mid)


def plot_pam4(rows):
    snr_kp4 = snr_for_ber(KP4_BER)
    def sel(prefix):
        return [r for r in rows if r["tag"].startswith(prefix)]
    def noise_series(L):
        pts = [r for r in sel("enob_noise") if r["loss_db"] == L] + \
              [r for r in sel("loss_nominal") if r["loss_db"] == L]
        return sorted(pts, key=lambda r: r["enob_nyq"])
    def ber_plot(ax, xs, gauss, counted, color, label, n_test):
        g = np.clip(np.array(gauss, float), 1e-30, None)
        ax.semilogy(xs, g, "-", color=color, label=label)
        c = np.array(counted, float)
        mk = c > 0
        ax.semilogy(np.array(xs)[mk], c[mk], "o", color=color, mfc=color, ms=6)
        ax.semilogy(np.array(xs)[~mk], np.full((~mk).sum(), 1.0 / (2 * n_test)), "v",
                    color=color, mfc="white", ms=6)
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.8))
    ax = axs[0, 0]
    for i, L in enumerate((10, 20, 30)):
        pts = noise_series(L)
        ber_plot(ax, [r["enob_nyq"] for r in pts], [r["ber_gauss"] for r in pts],
                 [r["ber_counted"] for r in pts], C[i], f"{L} dB", pts[0]["n_test_sym"])
    ax.set_xlabel("TI-ADC ENOB at Nyquist (sine, −1 dBFS)")
    ax.set_ylabel("Pre-FEC BER")
    ax.set_title("(d1) BER vs ENOB (6-bit, ENOB set by comparator noise)", fontsize=9, loc="left")
    ax = axs[0, 1]
    for i, L in enumerate((10, 20, 30)):
        pts = noise_series(L)
        ax.plot([r["enob_nyq"] for r in pts], [r["snr_db"] for r in pts], "o-", color=C[i], label=f"{L} dB")
        nb = sorted([r for r in sel("enob_N") if r["loss_db"] == L], key=lambda r: r["enob_nyq"])
        ax.plot([r["enob_nyq"] for r in nb], [r["snr_db"] for r in nb], "s", color=C[i], mfc="white", ms=6)
        if L == 30:
            for r in nb:
                ax.annotate(r["tag"][6:] + "b", (r["enob_nyq"], r["snr_db"]), textcoords="offset points",
                            xytext=(0, -11), ha="center", fontsize=7, color=INK)
    ax.axhline(snr_kp4, color=INK2, ls=":", lw=1)
    ax.text(0.99, snr_kp4 + 0.3, "SNR for BER = 2.4e-4 (%.1f dB)" % snr_kp4, color=INK2, fontsize=7,
            ha="right", transform=ax.get_yaxis_transform())
    ax.set_xlabel("TI-ADC ENOB at Nyquist")
    ax.set_ylabel("Slicer SNR (dB)")
    ax.set_title("(d2) slicer SNR vs ENOB (dots: noise sweep, squares: 4-8 bits)", fontsize=9, loc="left")
    ax.legend(fontsize=7, title="channel loss @28 GHz", title_fontsize=7, loc="upper left")
    ax = axs[1, 0]
    for i, L in enumerate((10, 20, 30)):
        pts = sorted([r for r in sel("skew_") if r["loss_db"] == L], key=lambda r: int(r["tag"][5:-2]))
        xs = [int(r["tag"][5:-2]) for r in pts]
        ber_plot(ax, xs, [r["ber_gauss"] for r in pts], [r["ber_counted"] for r in pts], C[i],
                 f"{L} dB", pts[0]["n_test_sym"])
    ax.set_xlabel("Timing-skew σ (fs rms)")
    ax.set_ylabel("Pre-FEC BER")
    ax.set_title("(d3) BER vs skew (other impairments nominal)", fontsize=9, loc="left")
    ax = axs[1, 1]
    for i, L in enumerate((10, 20, 30)):
        pts = sorted([r for r in sel("skew_") if r["loss_db"] == L], key=lambda r: int(r["tag"][5:-2]))
        ax.plot([int(r["tag"][5:-2]) for r in pts], [r["snr_db"] for r in pts], "o-", color=C[i], label=f"{L} dB")
    ax.axhline(snr_kp4, color=INK2, ls=":", lw=1)
    ax.set_xlabel("Timing-skew σ (fs rms)")
    ax.set_ylabel("Slicer SNR (dB)")
    ax.set_title("(d4) slicer SNR vs skew", fontsize=9, loc="left")
    ax.legend(fontsize=7, title="channel loss @28 GHz", title_fontsize=7, loc="center right")
    for ax in (axs[0, 0], axs[1, 0]):
        ax.set_ylim(1e-12, 1)
        ax.axhline(KP4_BER, color=INK2, ls=":", lw=1)
        ax.text(0.99, KP4_BER * 2, "KP4 pre-FEC limit 2.4e-4", ha="right", color=INK2, fontsize=7,
                transform=ax.get_yaxis_transform())
        ax.legend(fontsize=7, loc="lower left", title="Gaussian est. (lines)", title_fontsize=7)
    fig.text(0.01, 0.005, "Lines: Gaussian-tail estimate 0.75·Q(√(SNR/5)); curves below 1e-12 are off-scale.  "
             "Filled dots: counted BER (incl. DFE error propagation).  Open triangles: 0 errors in the run "
             "(plotted at 1/(2n)).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(FIG, "d_pam4_ber.png"))
    plt.close(fig)

    # SNR vs channel loss: nominal vs ideal ADC, plus equaliser/CTLE variants
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for i, (tag, lab, sty) in enumerate((("loss_idealADC", "ideal ADC (no quantization/timing errors)", "o-"),
                                         ("loss_nominal", "nominal 64×6-bit TI-SAR", "o-"))):
        pts = sorted(sel(tag), key=lambda r: r["loss_db"])
        ax.plot([r["loss_db"] for r in pts], [r["snr_db"] for r in pts], sty, color=C[i], label=lab)
    for j, (tag, lab, mk) in enumerate((("eq_ffe4+24_DFE1", "nominal ADC, FFE 4+24 + DFE", "D"),
                                        ("eq_ffe2+8_noDFE", "nominal ADC, FFE 2+8, no DFE", "^"),
                                        ("eq_noCTLE", "nominal ADC, no CTLE", "v"))):
        pts = sorted(sel(tag), key=lambda r: r["loss_db"])
        ax.plot([r["loss_db"] for r in pts], [r["snr_db"] for r in pts], mk, color=C[2 + j], ms=7, label=lab)
    ax.axhline(snr_kp4, color=INK2, ls=":", lw=1)
    ax.text(10, snr_kp4 + 0.6, "BER 2.4e-4 (Gaussian)", color=INK2, fontsize=7)
    ax.set_ylim(5, 75)
    ax.set_xlabel("Channel loss at 28 GHz (dB)")
    ax.set_ylabel("Slicer SNR (dB)")
    ax.set_title("(d5) slicer SNR vs channel loss (default: CTLE, FFE 2+8, 1-tap DFE)", fontsize=9, loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "d_pam4_vs_loss.png"))
    plt.close(fig)


def plot_pulses():
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    T = 1 / 56e9
    for i, L in enumerate((10, 20, 30)):
        pk = min(0.5 * L, 12.0)
        pr = tm.pulse_response(tm.ChannelParams(loss_db=L), f_th=35e9, ctle_peak_db=pk)
        t = (pr["t"] - pr["t"][pr["ipk"]]) / T
        m = (t > -4) & (t < 20)
        ax.plot(t[m], pr["p"][m], color=C[i], label=f"{L} dB + CTLE {pk:g} dB")
        ks = np.arange(-4, 21)
        ax.plot(ks, pr["h0"][pr["jm"] - 4: pr["jm"] + 21], "o", color=C[i], ms=3)
        pr0 = tm.pulse_response(tm.ChannelParams(loss_db=L), f_th=35e9, ctle_peak_db=0)
        t0 = (pr0["t"] - pr0["t"][pr0["ipk"]]) / T
        m0 = (t0 > -4) & (t0 < 20)
        ax.plot(t0[m0], pr0["p"][m0], color=C[i], lw=1, ls="--")
    ax.set_xlabel("Time from sampling point (UI)")
    ax.set_ylabel("Pulse response (V per V of TX swing)")
    ax.set_title("Channel + CTLE + 35 GHz T/H pulse responses (dashed: no CTLE)", fontsize=9, loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "channel_pulses.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
# (e) noise budget
# ----------------------------------------------------------------------------
def noise_budget(n_dies):
    """Each item: TI sine test at Nyquist with quantization + only that impairment.
    Its noise = N(q + item) - N(q) (powers relative to the signal), averaged over dies."""
    items = {
        "quantization (ideal 6-bit)": ({}, {}),
        "comparator offset": ({"comp_offset_sigma": NOM_SLICE.comp_offset_sigma}, {}),
        "comparator noise": ({"comp_noise_sigma": NOM_SLICE.comp_noise_sigma}, {}),
        "DAC cap mismatch": ({"dac_unit_sigma": NOM_SLICE.dac_unit_sigma}, {}),
        "kT/C sampling noise": ({"c_sample": NOM_SLICE.c_sample}, {}),
        "metastability": ({"tau": NOM_SLICE.tau}, {}),
        "front-end T/H noise": ({}, {"fe_noise_sigma": NOM_TI.fe_noise_sigma}),
        "slice offset mismatch": ({}, {"os_sigma": NOM_TI.os_sigma}),
        "slice gain mismatch": ({}, {"gain_sigma": NOM_TI.gain_sigma}),
        "timing skew": ({}, {"skew_sigma": NOM_TI.skew_sigma}),
        "sampling jitter": ({}, {"jitter_sigma": NOM_TI.jitter_sigma}),
    }
    def nrel(skw, tkw):
        vals = []
        for d in range(n_dies):
            p = ti_params(dict(IDEAL_SLICE_KW, **skw), **dict(IDEAL_TI_KW, **tkw))
            vals.append(10 ** (-tm.sine_test_ti(tm.TIADC(p, seed=d), seed=400 + d)["sndr_db"] / 10))
        return float(np.mean(vals))
    nq = nrel({}, {})
    out = {}
    fin = tm.coherent_bin(16384, 0.49) / 16384 * NOM_TI.fs
    a = 0.5 * NOM_SLICE.vfs * 10 ** (-1 / 20)
    ps = a * a / 2
    analytic = {
        "quantization (ideal 6-bit)": NOM_SLICE.lsb ** 2 / 12 / ps,
        "comparator noise": None,
        "kT/C sampling noise": NOM_SLICE.ktc_sigma ** 2 / ps,
        "front-end T/H noise": NOM_TI.fe_noise_sigma ** 2 / ps,
        "slice offset mismatch": NOM_TI.os_sigma ** 2 / ps,
        "slice gain mismatch": NOM_TI.gain_sigma ** 2,
        "timing skew": (2 * np.pi * fin * NOM_TI.skew_sigma) ** 2,
        "sampling jitter": (2 * np.pi * fin * NOM_TI.jitter_sigma) ** 2,
    }
    for k, (skw, tkw) in items.items():
        n = nq if k.startswith("quant") else max(nrel(skw, tkw) - nq, 0.0)
        out[k] = {"noise_rel": n, "sndr_if_alone_db": float(-10 * np.log10(max(n, 1e-30))),
                  "analytic_noise_rel": analytic.get(k)}
    tot = sum(v["noise_rel"] for v in out.values())
    for v in out.values():
        v["share_pct"] = 100 * v["noise_rel"] / tot
    allon = []
    for d in range(n_dies):
        allon.append(tm.sine_test_ti(tm.TIADC(NOM_TI, seed=d), seed=400 + d)["sndr_db"])
    return {"items": out, "sum_sndr_db": float(-10 * np.log10(tot)),
            "all_on_sndr_db_mean_of_powers": float(-10 * np.log10(np.mean(10 ** (-np.array(allon) / 10)))),
            "all_on_sndr_db_per_die": [float(x) for x in allon], "fin_hz": fin,
            "note": "Nyquist sine, -1 dBFS at ADC input, %d dies; shares of the summed noise power" % n_dies}


def plot_budget(b):
    items = sorted(b["items"].items(), key=lambda kv: kv[1]["share_pct"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    names = [k for k, _ in items]
    sh = [v["share_pct"] for _, v in items]
    y = np.arange(len(names))
    ax.barh(y, sh, color=C[0], height=0.62)
    for yi, (k, v) in zip(y, items):
        txt = ("%.1f%%  (%.1f dB alone)" % (v["share_pct"], v["sndr_if_alone_db"])
               if v["noise_rel"] > 0 else "no timeout seen in this run")
        ax.text(v["share_pct"] + 0.6, yi, txt, va="center", fontsize=7, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlim(0, max(sh) * 1.55)
    ax.set_xlabel("Share of total noise+distortion power at Nyquist (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("(e) Nominal noise budget: sum → %.1f dB, all-on sim → %.1f dB"
                 % (b["sum_sndr_db"], b["all_on_sndr_db_mean_of_powers"]), fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e_noise_budget.png"))
    plt.close(fig)


def plot_spectrum():
    adc = tm.TIADC(NOM_TI, seed=0)
    npts = 16384
    j = tm.coherent_bin(npts, 0.49)
    fin = j / npts * NOM_TI.fs
    rng = np.random.default_rng(1)
    t = np.arange(npts) / NOM_TI.fs + adc.timing_error(npts, rng)
    hth = 1 / (1 + 1j * fin / NOM_TI.f_th)
    x = 0.5 * NOM_SLICE.vfs * 10 ** (-1 / 20) * np.sin(2 * np.pi * fin * t + np.angle(hth) + 0.3)
    y = adc.convert(x, rng)
    sp = np.abs(np.fft.rfft(y)) ** 2
    sp_db = 10 * np.log10(sp / sp.max() + 1e-20)
    f = np.arange(len(sp)) / npts * NOM_TI.fs / 1e9
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(f, sp_db, color=C[0], lw=0.6)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Power (dBc)")
    ax.set_ylim(-110, 5)
    ax.set_title("Nominal 64×6-bit TI-ADC output, f_in = %.2f GHz, SNDR = %.1f dB"
                 % (fin / 1e9, tm.sndr_from_samples(y, j)), fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ti_spectrum_nominal.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw figures from results.json")
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    if args.plot_only:
        with open(os.path.join(HERE, "results.json")) as f:
            res = json.load(f)
        plot_all(res)
        return
    n_dies = 4 if args.quick else 16
    n_sym = 200_000 if args.quick else 1_000_000
    n_meta = 400_000 if args.quick else 4_000_000
    t0 = time.time()
    res = {"assumptions": {"slice": NOM_SLICE.__dict__, "ti": {k: v for k, v in NOM_TI.__dict__.items() if k != "slice"},
                           "channel": tm.ChannelParams().__dict__, "link": tm.LinkParams().__dict__,
                           "ctle_rule": "peak = min(0.5*loss_dB, 12) dB unless set"}}
    with Pool(4) as pool:
        async_pam = pool.map_async(_pam4_job, pam4_jobs(n_sym))
        res["a_slice"] = sweep_slice(n_dies); print("a done %.0fs" % (time.time() - t0), flush=True)
        res["b_meta"] = sweep_meta(n_meta); print("b done %.0fs" % (time.time() - t0), flush=True)
        res["c_skew"] = sweep_skew(n_dies); print("c done %.0fs" % (time.time() - t0), flush=True)
        res["e_budget"] = noise_budget(n_dies); print("e done %.0fs" % (time.time() - t0), flush=True)
        nom = [tm.sine_test_ti(tm.TIADC(NOM_TI, seed=d), seed=500 + d) for d in range(n_dies)]
        low = [tm.sine_test_ti(tm.TIADC(NOM_TI, seed=d), fin_frac=0.01, seed=500 + d) for d in range(n_dies)]
        m48 = [tm.sine_test_ti(tm.TIADC(replace(NOM_TI, m=48), seed=d), seed=500 + d) for d in range(n_dies)]
        n7 = [tm.sine_test_ti(tm.TIADC(ti_params({"nbits": 7}), seed=d), seed=500 + d) for d in range(n_dies)]
        sl = [tm.sine_test_slice(tm.SARSlice(NOM_SLICE, NOM_TI.fs_slice, seed=d), seed=100 + d) for d in range(n_dies)]
        def summ(v):
            s = np.array([x["sndr_db"] for x in v])
            return {"median_db": float(np.median(s)), "p10_db": float(np.percentile(s, 10)),
                    "min_db": float(s.min()), "max_db": float(s.max()), "fin_hz": v[0]["fin_hz"],
                    "enob_median": float(tm.enob_from_sndr(np.median(s)))}
        res["nominal_sine"] = {"TI_64x6b_nyquist": summ(nom), "TI_64x6b_low": summ(low),
                               "TI_48x6b_nyquist": summ(m48), "TI_64x7b_nyquist": summ(n7),
                               "slice_6b_nyquist": summ(sl)}
        print("nominal sine done %.0fs" % (time.time() - t0), flush=True)
        res["d_pam4"] = async_pam.get()
    print("pam4 done %.0fs" % (time.time() - t0), flush=True)
    res["runtime_s"] = time.time() - t0
    res["quick"] = args.quick
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    plot_all(res)
    print("all done %.0fs" % (time.time() - t0))


def plot_all(res):
    plot_slice(res["a_slice"]); plot_meta(res["b_meta"]); plot_skew(res["c_skew"])
    plot_pam4(res["d_pam4"]); plot_budget(res["e_budget"]); plot_pulses(); plot_spectrum()


if __name__ == "__main__":
    main()
