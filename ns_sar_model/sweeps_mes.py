"""Mismatch error shaping (DWA on thermometer MSBs) sweeps. Writes results_mes.json, mes.png."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ns_sar_model import run

SEEDS = (1, 2, 3, 4, 5)
REAL = dict(sigma_comp=300e-6, sigma_r=50e-6, gain_err=0.02)   # mismatch set separately


def stats(over):
    v = [run(over, s) for s in SEEDS]
    return float(np.mean(v)), float(np.min(v))


base = {"order": 3, "cs": 200e-15, "shape_ktc": 1}
R = {}
# H. SNDR vs unit mismatch, binary DAC vs 4 thermometer MSBs with DWA (other noise off)
mms = [0.0, 0.0025, 0.005, 0.01, 0.02]
R["H_binary"] = [stats({**base, "sigma_unit": m}) for m in mms]
R["H_dwa4"] = [stats({**base, "sigma_unit": m, "n_therm": 4, "mes": 1}) for m in mms]

# I. SNDR vs Cs, mismatch tied to unit-cap size (Pelgrom), all other non-idealities on
caps = [25e-15, 50e-15, 100e-15, 200e-15, 400e-15, 800e-15]
cases = {
    "shaped kT/C, binary DAC, A=1%": {"shape_ktc": 1, "pelgrom_a": 0.01},
    "shaped kT/C, DWA 4 MSB, A=1%": {"shape_ktc": 1, "pelgrom_a": 0.01, "n_therm": 4, "mes": 1},
    "shaped kT/C, binary DAC, A=0.5%": {"shape_ktc": 1, "pelgrom_a": 0.005},
    "shaped kT/C, DWA 4 MSB, A=0.5%": {"shape_ktc": 1, "pelgrom_a": 0.005, "n_therm": 4, "mes": 1},
    "kT/C not shaped, DWA 4 MSB, A=1%": {"shape_ktc": 0, "pelgrom_a": 0.01, "n_therm": 4, "mes": 1},
}
R["I"] = {k: [stats({"order": 3, "cs": c, **REAL, **o}) for c in caps] for k, o in cases.items()}

json.dump({"R": R, "mms": mms, "caps": caps, "REAL": REAL, "seeds": SEEDS},
          open("results_mes.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
a = ax[0]
x = [m * 100 for m in mms]
for k, lab, st in (("H_binary", "binary DAC, no MES", "s--"), ("H_dwa4", "4 MSBs thermometer + DWA", "o-")):
    mean = [v[0] for v in R[k]]; lo = [v[1] for v in R[k]]
    a.plot(x, mean, st, label=lab + " (mean)")
    a.plot(x, lo, st[0] + ":", alpha=.5, label=lab + " (worst of 5)")
a.axhline(80, ls="--", c="gray"); a.set_ylim(55, 95)
a.set_xlabel("DAC unit-cap mismatch sigma (%)"); a.set_ylabel("SNDR (dB)")
a.set_title("H. Mismatch shaping, order 3, kT/C shaped, other noise off")
a.legend(fontsize=8); a.grid(alpha=.3)

a = ax[1]
cf = [c * 1e15 for c in caps]
styles = ["s--", "o-", "s--", "o-", "^:"]
cols = ["C0", "C0", "C1", "C1", "C3"]
for (k, v), st, col in zip(R["I"].items(), styles, cols):
    a.semilogx(cf, [m for m, _ in v], st, color=col, label=k)
a.set_xticks(cf); a.set_xticklabels([f"{c:.0f}" for c in cf]); a.minorticks_off()
a.axhline(80, ls="--", c="gray"); a.set_ylim(55, 95)
a.set_xlabel("Sampling cap Cs per side (fF); unit cap = Cs/256")
a.set_title("I. All non-idealities, mismatch from cap size (sigma = A/sqrt(Cu in fF))")
a.legend(fontsize=7.5, loc="lower right"); a.grid(alpha=.3)
fig.suptitle("NS-SAR with mismatch error shaping: 10 MHz, OSR 8, 8-bit SAR, order 3 (mean of 5 mismatch draws)", fontsize=10)
fig.tight_layout(); fig.savefig("mes.png", dpi=130)
print(json.dumps(R, indent=1))
