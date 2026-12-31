"""Sweeps for background calibration (TI-ADC blind LMS, SAR LMS vs MLP)."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import model as m  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})
R = {}
N_TI = 1 << 23


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=130)
    plt.close(fig)


def smooth(x, k=50):
    k = max(1, k)
    return np.convolve(x, np.ones(k) / k, mode='valid')


# ---------------------------------------------------------------- TI ----
def _ti_job(args):
    mu_s, seed = args
    p = m.ti_params()
    mis = m.ti_draw_mismatch(p, seed=seed)
    sig = m.BandNoise(p, N_TI, seed=seed)
    y, ref = m.ti_adc_samples(p, mis, N_TI, sig, seed=seed + 1)
    raw = m.sndr_db(ref, y - ref)
    _, h, _ = m.ti_calibrate(y, p, mu_s=mu_s, ref=ref)
    ic = m.ideal_corrections(mis)
    nb = len(h['sndr'])
    tail = slice(nb - nb // 5, nb)
    derr = (h['d'][tail] - ic['d'][None, :])[:, 1:]
    return dict(mu_s=mu_s, seed=seed, raw_sndr=raw, sndr=h['sndr'],
                final_sndr=float(h['sndr'][tail].mean()),
                skew_err_rms_ps=float(np.sqrt(np.mean(derr ** 2)) * 1e12),
                skew_true_ps=(ic['d'] * 1e12).tolist(), d_traj_ps=(h['d'][::16] * 1e12).tolist(),
                gain_err=float(np.sqrt(np.mean((h['c'][-1] - ic['c']) ** 2))),
                offset_err=float(np.sqrt(np.mean((h['o'][-1] - ic['o']) ** 2))))


def ti_sweeps(pool):
    mus = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    jobs = [(mu, sd) for mu in mus for sd in (0, 1)]
    res = pool.map(_ti_job, jobs)
    block = 256 * 4
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for r in res:
        if r['seed'] != 0:
            continue
        s = smooth(r['sndr'], 256)
        ax[0].plot((np.arange(len(s)) + 128) * block / 1e6, s, lw=0.9,
                   label=('offset+gain only' if r['mu_s'] == 0 else f'+ skew, mu_s = {r["mu_s"]:g}'))
    ax[0].axhline(res[0]['raw_sndr'], color='k', ls=':', lw=0.8)
    ax[0].text(0.2, res[0]['raw_sndr'] + 0.5, 'uncalibrated', fontsize=7)
    ax[0].set_xlabel('samples processed (millions)  [4 GS/s: 1 M = 0.25 ms]')
    ax[0].set_ylabel('SNDR vs ideal (dB), 256-block avg')
    ax[0].set_title('Blind background TI-ADC calibration (M=4, seed 0)\n'
                    'mismatch: offset 5 mV, gain 1 %, skew 1 ps rms', fontsize=8)
    ax[0].legend(fontsize=7, loc='lower right')
    mu_nz = [x for x in mus if x > 0]
    e = [np.mean([r['skew_err_rms_ps'] for r in res if r['mu_s'] == mu]) for mu in mu_nz]
    e0 = np.mean([r['skew_err_rms_ps'] for r in res if r['mu_s'] == 0])
    sn = [np.mean([r['final_sndr'] for r in res if r['mu_s'] == mu]) for mu in mu_nz]
    ax[1].loglog(mu_nz, e, 'o-', label='residual skew (rms, last 20 %)')
    ax[1].axhline(e0, color='k', ls=':', lw=0.8, label='no skew calibration')
    k = int(np.argmin(e))
    ax[1].loglog(mu_nz[k:], e[k] * np.sqrt(np.array(mu_nz[k:]) / mu_nz[k]), 'k--', lw=0.7, label='~ sqrt(mu) (gradient noise)')
    ax[1].set_xlabel('skew step size mu_s (per 1024-sample block)')
    ax[1].set_ylabel('residual skew rms (ps)')
    ax[1].set_title('Speed/accuracy trade-off (8.4 M samples, 2 seeds)\n'
                    'small mu: not converged yet; large mu: noisy', fontsize=8)
    ax2 = ax[1].twinx()
    ax2.semilogx(mu_nz, sn, 's:', color='C3', ms=4)
    ax2.set_ylabel('final SNDR (dB)', color='C3')
    ax2.grid(False)
    ax[1].legend(fontsize=7, loc='center left')
    save(fig, 'fig1_ti_convergence.png')
    R['ti'] = dict(mu_s=mus, runs=[{k2: v for k2, v in r.items() if k2 not in ('sndr', 'd_traj_ps')} for r in res],
                   mean_skew_err_ps=dict(zip([str(x) for x in mu_nz], e)), skew_err_no_cal_ps=e0,
                   mean_final_sndr=dict(zip([str(x) for x in mu_nz], sn)),
                   n_samples=N_TI)
    # skew trajectories for the best mu
    best = mu_nz[k]
    r = [x for x in res if x['mu_s'] == best and x['seed'] == 0][0]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    d = np.array(r['d_traj_ps'])
    tt = np.arange(d.shape[0]) * 16 * block / 1e6
    for q in range(1, 4):
        l, = ax.plot(tt, d[:, q], lw=0.8, label=f'channel {q} estimate')
        ax.axhline(r['skew_true_ps'][q], color=l.get_color(), ls='--', lw=0.8)
    ax.set_xlabel('samples (millions)')
    ax.set_ylabel('skew estimate rel. to ch0 (ps)')
    ax.set_title(f'Skew estimates, mu_s = {best:g} (dashed: true)')
    ax.legend(fontsize=7)
    save(fig, 'fig2_ti_skew_tracks.png')


def offset_misadjustment():
    sigma = 0.1
    mus = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
    rng = np.random.default_rng(0)
    v = []
    for mu in mus:
        y = 0.01 + sigma * rng.standard_normal(200000)
        o = m.lms_offset_trajectory(y, mu)
        v.append(np.var(o[int(20 / mu):]))
    th = mus * sigma ** 2 / (2 - mus)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.loglog(mus, np.sqrt(v), 'o', label='sim: std of offset estimate')
    ax.loglog(mus, np.sqrt(th), 'k-', lw=0.8, label=r'theory $\sigma\sqrt{\mu/(2-\mu)}$')
    ax.loglog(mus, 1 / mus, 'C1--', lw=0.8, label='time constant 1/mu (samples)')
    ax.set_xlabel('LMS step mu')
    ax.set_ylabel('std / samples')
    ax.set_title('Offset LMS: accuracy vs speed (input noise 0.1 rms)')
    ax.legend(fontsize=7)
    save(fig, 'fig3_lms_misadjustment.png')
    R['offset_misadjustment'] = dict(mu=mus.tolist(), var_sim=[float(x) for x in v], var_theory=th.tolist())


# --------------------------------------------------------------- SAR ----
def sar_lms_convergence():
    p = m.sar_params(a3=0.0)
    sar = m.SAR(p, seed=0)
    n = 60000
    x = m.background_input(n, seed=1)
    b = sar.convert(x, seed=2)
    r = sar.reference(x)
    F = m.features(b, 'linear')
    wt = np.concatenate([sar.w_true, [0.0]])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    out = {}
    for mu in (0.003, 0.01, 0.03, 0.1, 0.3):
        _, tr = m.nlms(F, r, mu, w0=np.concatenate([sar.w_nom, [0.0]]), track=200)
        it = np.array([q[0] for q in tr])
        err = np.array([np.linalg.norm(q[1][:-1] - sar.w_true) / np.linalg.norm(sar.w_true) for q in tr])
        ax.loglog(np.maximum(it, 1), err, label=f'NLMS mu = {mu:g}')
        out[str(mu)] = dict(samples=it.tolist(), rel_weight_err=err.tolist())
    e0 = np.linalg.norm(sar.w_nom - sar.w_true) / np.linalg.norm(sar.w_true)
    ax.axhline(e0, color='k', ls=':', lw=0.8, label='nominal weights')
    ax.set_xlabel('reference samples used')
    ax.set_ylabel('||w - w_true|| / ||w_true||')
    ax.set_title('SAR weight LMS with a reference ADC (no front-end NL)')
    ax.legend(fontsize=7)
    save(fig, 'fig4_sar_lms_convergence.png')
    R['sar_lms_convergence'] = dict(runs=out, nominal_rel_err=float(e0), wt_check=float(np.linalg.norm(wt)))


def _sar_job(args):
    ntr, seed = args
    sar = m.SAR(seed=0)
    xt, k = m.sine_test()
    bt = sar.convert(xt, seed=5)
    x = m.background_input(ntr, seed=100 + seed)
    b = sar.convert(x, seed=200 + seed)
    r = sar.reference(x, seed=300 + seed)
    t = time.time()
    cal = m.Calibrators(sar).fit(b, r, seed=seed)
    out = {nm: float(m.enob_from_sine(cal.apply(bt, nm), k)[0]) for nm in ('lms', 'ls_lin', 'ls_poly', 'mlp', 'hybrid')}
    out['fit_time_s'] = time.time() - t
    out['ntr'] = ntr
    return out


def sar_data_sweep(pool):
    ntrs = [100, 300, 1000, 3000, 10000, 30000]
    res = pool.map(_sar_job, [(n, 0) for n in ntrs])
    sar = m.SAR(seed=0)
    xt, k = m.sine_test()
    bt = sar.convert(xt, seed=5)
    e_nom = m.enob_from_sine(bt @ sar.w_nom, k)[0]
    p0 = m.sar_params(sigma_unit=0.0, a3=0.0)
    s0 = m.SAR(p0, seed=0)
    e_ideal = m.enob_from_sine(s0.convert(xt, seed=5) @ s0.w_nom, k)[0]
    labels = dict(lms='LMS (1 pass) on bits', ls_lin='LS linear (= converged LMS)',
                  ls_poly='LS bits + y^2, y^3 terms', mlp='MLP 12-64-1 on raw bits',
                  hybrid='LS linear + MLP 1-8-8-1 residual')
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    for nm, mk in zip(labels, 'os^vD'):
        ax[0].semilogx(ntrs, [r[nm] for r in res], mk + '-', ms=4, label=labels[nm])
    ax[0].axhline(e_nom, color='k', ls=':', lw=0.8)
    ax[0].text(110, e_nom + 0.08, 'nominal weights (no cal)', fontsize=7)
    ax[0].axhline(e_ideal, color='g', ls=':', lw=0.8)
    ax[0].text(110, e_ideal - 0.2, 'no mismatch, no NL, nominal weights', fontsize=7, color='g')
    ax[0].set_ylim(5, 11.2)
    off = [f"{r['mlp']:.1f} b @ {r['ntr']}" for r in res if r['mlp'] < 5]
    if off:
        ax[0].text(110, 5.2, 'MLP off scale:\n' + '\n'.join(off), fontsize=7, color='C3')
    ax[0].set_xlabel('reference (training) samples')
    ax[0].set_ylabel('ENOB on 0.95 FS test sine (bits)')
    ax[0].set_title('12-step radix-1.8 SAR, cap mismatch + a3 = -0.005', fontsize=8)
    ax[0].legend(fontsize=7, loc='lower right')
    ops = m.ops_table()
    names = list(labels)
    mac = [ops[{'lms': 'lms_linear', 'ls_lin': 'lms_linear', 'ls_poly': 'lms_poly',
                'mlp': 'mlp_direct', 'hybrid': 'lms_plus_mlp'}[n]]['mac'] for n in names]
    act = [ops[{'lms': 'lms_linear', 'ls_lin': 'lms_linear', 'ls_poly': 'lms_poly',
                'mlp': 'mlp_direct', 'hybrid': 'lms_plus_mlp'}[n]]['act'] for n in names]
    best = [res[-1][n] for n in names]
    for i, n in enumerate(names):
        ax[1].scatter(mac[i] + 4 * act[i], best[i], s=40, marker='os^vD'[i], color=f'C{i}', label=labels[n])
        if n != 'lms':
            txt = f'{mac[i]} MAC + {act[i]} tanh' + (' (LMS and LS)' if n == 'ls_lin' else '')
            ax[1].annotate(txt, (mac[i] + 4 * act[i], best[i]), (6, -10), textcoords='offset points', fontsize=7)
    ax[1].legend(fontsize=6, loc='lower left')
    ax[1].set_xscale('log')
    ax[1].set_xlabel('ops per sample (MAC + 4 x tanh, rough proxy)')
    ax[1].set_ylabel('ENOB at 30k training samples')
    ax[1].set_title('Accuracy vs hardware-cost proxy', fontsize=8)
    ax[1].set_xlim(8, 2000)
    save(fig, 'fig5_sar_enob_vs_data.png')
    R['sar_data_sweep'] = dict(results=res, enob_nominal=float(e_nom), enob_ideal=float(e_ideal), ops=ops)


def sar_residuals():
    sar = m.SAR(seed=0)
    x = m.background_input(10000, seed=1)
    b = sar.convert(x, seed=2)
    r = sar.reference(x)
    cal = m.Calibrators(sar).fit(b, r)
    xs = np.linspace(-0.97, 0.97, 4000)
    bs = sar.convert(xs, seed=9)
    fig, ax = plt.subplots(figsize=(7, 4))
    out = {}
    lsb = 2 / 2 ** 10
    for nm, lab in (('ls_lin', 'LS linear'), ('ls_poly', 'LS + poly'), ('mlp', 'MLP on bits'), ('hybrid', 'LS + MLP residual')):
        e = cal.apply(bs, nm) - xs
        ax.plot(xs, smooth(e, 1) / lsb, '.', ms=1, alpha=0.5, label=f'{lab}: rms {np.std(e)/lsb:.2f} LSB10')
        out[nm] = float(np.std(e))
    ax.set_ylim(-4, 4)
    ax.set_xlabel('input (FS)')
    ax.set_ylabel('error (LSB of a 10-bit ADC)')
    ax.set_title('Residual error vs input after calibration (10k training samples)')
    ax.legend(fontsize=7, markerscale=8)
    save(fig, 'fig6_sar_residuals.png')
    R['sar_residual_rms'] = out


if __name__ == '__main__':
    t0 = time.time()
    with Pool(4) as pool:
        for fn in (lambda: ti_sweeps(pool), offset_misadjustment, sar_lms_convergence,
                   lambda: sar_data_sweep(pool), sar_residuals):
            t1 = time.time()
            fn()
            print(f'step: {time.time()-t1:.1f} s', flush=True)
    R['runtime_s'] = time.time() - t0
    with open(os.path.join(HERE, 'results.json'), 'w') as f:
        json.dump(R, f, indent=1, default=float)
    print('total', R['runtime_s'])
