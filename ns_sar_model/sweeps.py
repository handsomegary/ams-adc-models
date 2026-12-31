"""Sweeps and noise budget for the NS-SAR behavioral model. Writes results.json and figures."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ns_sar_model import run, simulate, sndr, NOMINAL

SEEDS = (1, 2, 3)


def avg(over):
    return float(np.mean([run(over, s) for s in SEEDS]))


R = {}
# A. ideal quantization-limited SNDR vs OSR and order
osrs = [4, 6, 8, 12, 16]
R["A"] = {o: [run({"order": o, "osr": x, "cs": 0}) for x in osrs] for o in (1, 2, 3)}

# reference realistic non-idealities (assumptions, 28 nm, see README)
REAL = dict(sigma_comp=300e-6, sigma_r=50e-6, gain_err=0.02, sigma_unit=0.005)

# B. kT/C: SNDR vs Cs, conventional vs shaped, order 2 and 3, other noise off
caps = [50e-15, 100e-15, 200e-15, 400e-15, 800e-15]
R["B"] = {f"o{o}_shape{s}": [avg({"order": o, "cs": c, "shape_ktc": s}) for c in caps]
          for o in (2, 3) for s in (0, 1)}

base3 = {"order": 3, "cs": 200e-15, "shape_ktc": 1}
# C. loop-filter (residue) noise
srs = [0, 25e-6, 50e-6, 100e-6, 200e-6, 400e-6]
R["C"] = [avg({**base3, "sigma_r": x}) for x in srs]
# D. loop gain error
ges = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
R["D"] = [avg({**base3, "gain_err": -x}) for x in ges]
# E. DAC unit mismatch
mms = [0.0, 0.0025, 0.005, 0.01, 0.02]
R["E"] = [avg({**base3, "sigma_unit": x}) for x in mms]
# F. comparator noise
cns = [0.0, 100e-6, 300e-6, 1e-3, 3e-3]
R["F"] = [avg({**base3, "sigma_comp": x}) for x in cns]

# G. budget at the nominal design point: each source alone, then all
nom = {"order": 3, "osr": 8, "nbit": 8}
items = [
    ("quantization only", {"cs": 0}),
    ("kT/C 200 fF, not shaped", {"cs": 200e-15, "shape_ktc": 0}),
    ("kT/C 200 fF, shaped", {"cs": 200e-15, "shape_ktc": 1}),
    ("loop-filter noise 50 uV", {"cs": 0, "sigma_r": 50e-6}),
    ("loop gain error 2%", {"cs": 0, "gain_err": -0.02}),
    ("DAC unit mismatch 0.5%", {"cs": 0, "sigma_unit": 0.005}),
    ("comparator noise 300 uV", {"cs": 0, "sigma_comp": 300e-6}),
    ("all, kT/C not shaped", {"cs": 200e-15, "shape_ktc": 0, **REAL}),
    ("all, kT/C shaped", {"cs": 200e-15, "shape_ktc": 1, **REAL}),
]
R["G"] = [(name, avg({**nom, **o})) for name, o in items]
# same budget for order 2 for comparison
R["G2"] = [(name, avg({**nom, "order": 2, **o})) for name, o in items]

json.dump({"R": R, "REAL": REAL, "NOMINAL": NOMINAL}, open("results.json", "w"), indent=1, default=str)

# ---------- figures ----------
fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
a = ax[0, 0]
for o in (1, 2, 3):
    a.plot(osrs, R["A"][o], "o-", label=f"order {o}")
a.axhline(80, ls="--", c="gray"); a.set_xlabel("OSR"); a.set_ylabel("SNDR (dB)")
a.set_title("A. Quantization only (8-bit SAR)"); a.legend(); a.grid(alpha=.3)

a = ax[0, 1]
cf = [c * 1e15 for c in caps]
for k, v in R["B"].items():
    o, s = k.split("_")
    a.semilogx(cf, v, "o-" if s.endswith("1") else "s--",
               label=f"{o.replace('o','order ')}, kT/C {'shaped' if s.endswith('1') else 'not shaped'}")
a.set_xticks(cf); a.set_xticklabels([f"{c:.0f}" for c in cf]); a.minorticks_off()
a.axhline(80, ls="--", c="gray"); a.set_xlabel("Sampling cap Cs per side (fF)")
a.set_title("B. kT/C noise vs Cs (OSR 8)"); a.legend(fontsize=8); a.grid(alpha=.3)

a = ax[0, 2]
a.plot([x * 1e6 for x in srs], R["C"], "o-")
a.axhline(80, ls="--", c="gray"); a.set_xlabel("Loop-filter noise (uV rms, diff)")
a.set_title("C. Residue / integrator noise"); a.grid(alpha=.3)

a = ax[1, 0]
a.plot([x * 100 for x in ges], R["D"], "o-")
a.axhline(80, ls="--", c="gray"); a.set_xlabel("Loop gain error (%)"); a.set_ylabel("SNDR (dB)")
a.set_title("D. Integrator gain error"); a.grid(alpha=.3)

a = ax[1, 1]
a.plot([x * 100 for x in mms], R["E"], "o-")
a.axhline(80, ls="--", c="gray"); a.set_xlabel("DAC unit-cap mismatch sigma (%)")
a.set_title("E. DAC mismatch (no shaping)"); a.grid(alpha=.3)

a = ax[1, 2]
a.semilogx([max(x, 3e-5) * 1e6 for x in cns], R["F"], "o-")
a.axhline(80, ls="--", c="gray"); a.set_xlabel("Comparator noise (uV rms)")
a.set_title("F. Comparator noise"); a.grid(alpha=.3)
for a in ax.flat:
    a.set_ylim(40, 100)
fig.suptitle("NS-SAR behavioral sweeps: 10 MHz BW, 8-bit SAR, fs = 160 MS/s (OSR 8); B-F at order 3, Cs 200 fF, kT/C shaped", fontsize=10)
fig.tight_layout()
fig.savefig("sweeps.png", dpi=130)

# budget bar chart
fig, a = plt.subplots(figsize=(9, 4.2))
names = [n for n, _ in R["G"]]
v3 = [v for _, v in R["G"]]; v2 = [v for _, v in R["G2"]]
yy = np.arange(len(names))
a.barh(yy + 0.2, v3, 0.4, label="order 3")
a.barh(yy - 0.2, v2, 0.4, label="order 2")
a.axvline(80, ls="--", c="gray")
a.set_yticks(yy); a.set_yticklabels(names); a.invert_yaxis()
a.set_xlim(50, 100); a.set_xlabel("SNDR (dB), each source alone, then all together")
a.set_title("Noise budget at 10 MHz, OSR 8, 8-bit SAR")
for i, (x3, x2) in enumerate(zip(v3, v2)):
    a.text(x3 + .3, i + .2, f"{x3:.1f}", va="center", fontsize=8)
    a.text(x2 + .3, i - .2, f"{x2:.1f}", va="center", fontsize=8)
a.legend(loc="lower right"); fig.tight_layout(); fig.savefig("budget.png", dpi=130)

# spectrum at the realistic shaped point
p = dict(NOMINAL); p.update({"order": 3, "cs": 200e-15, "shape_ktc": 1, **REAL})
y, fs, k = simulate(p, np.random.default_rng(1))
s, spec = sndr(y, fs, k, p["bw"])
f = np.fft.rfftfreq(len(y), 1 / fs)
spec_db = 10 * np.log10(spec / spec.max() + 1e-30)
fig, a = plt.subplots(figsize=(8, 3.8))
a.semilogx(f[1:] / 1e6, spec_db[1:], lw=.6)
a.axvline(10, ls="--", c="gray")
a.set_xlabel("Frequency (MHz)"); a.set_ylabel("dBFS (Hann)"); a.set_ylim(-160, 5)
a.set_title(f"Output spectrum, order 3, all non-idealities, kT/C shaped: SNDR {s:.1f} dB in 10 MHz")
a.grid(alpha=.3); fig.tight_layout(); fig.savefig("spectrum.png", dpi=130)
print(json.dumps({"A": R["A"], "B": R["B"], "C": R["C"], "D": R["D"], "E": R["E"], "F": R["F"],
                  "G": R["G"], "G2": R["G2"], "spectrum_sndr": s}, indent=1))
