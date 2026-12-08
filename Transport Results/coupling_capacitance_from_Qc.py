"""
Coupling capacitance and coupling-induced frequency pull of the GrAl resonators,
from the coupling quality factors returned by the circle fits.

Model
-----
Each resonator is an open-ended half-wave line of characteristic impedance
    Z_r = sqrt((L'_g + L_sheet / w) / C')
whose end is coupled through a capacitance Cc to a feedline of impedance Z0.
The feedline is seen by the resonator as Z0/2 (both directions in parallel).
Near resonance the line is a parallel LC circuit with C_eff = C' l / 2, so

    Qc      = pi / (Z_r * Z0 * (omega * Cc)**2)          -> gives Cc from Qc
    df / f  = -Cc / (2 * C_eff) = -Cc / (C' * l)         -> frequency pull

and the frequency of resonator i is

    f_i = 1 / (2 * sqrt((C' l_i + 2 Cc) * (L'_g l_i + L_sheet l_i / w)))

Because Z_r depends on L_sheet, Cc and L_sheet are found self-consistently.
One Cc is used per chip (all eight resonators have the same coupling geometry):
the median over the resonators, which is robust against the few poor circle fits.

Inputs
------
* C_lg_final_widths_coupling.py   (geometry, frequencies; in the same folder)
* the 'data_all ... .pickle' files of the circle fits, in the sub-folders of
  DATA_DIR. In those files kappa_c is an angular rate, so Qc = 2 pi f / kappa_c.

Run:  python coupling_capacitance_from_Qc.py
"""
import glob
import io
import contextlib
import os
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "Microwave Resonator Results")
GEOMETRY_SCRIPT = os.path.join(HERE, "C_lg_final_widths_coupling.py")
Z0 = 50.0                      # feedline impedance [ohm]
QC_VALID = (1e3, 1e6)          # circle fits outside this range are treated as failed

FOLDERS = {
    "Sample A": "Lk Fit 3.0e-5",
    "Sample B": "Lk fit 3.3e-5",
    "Sample C": "Lk 3.4e-5",
    "Sample D": "Lk fit 6.7e-6 cooled",
    "Sample E": "Lk fit 6.9e-6 cooled",
    "Sample F": "Lk fit 7.1e-6 cooled",
}

# Load geometry, frequencies and the CPW functions from the fit script
plt.show = lambda *a, **k: None
geo = {"__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(GEOMETRY_SCRIPT).read(), GEOMETRY_SCRIPT, "exec"), geo)
plt.close("all")
datasets = geo["datasets"]


def load_quality_factors(sample):
    folder = os.path.join(DATA_DIR, FOLDERS[sample])
    data = pickle.load(open(glob.glob(os.path.join(folder, "data_all*.pickle"))[0], "rb"))
    d = [v for v in data.values() if isinstance(v, dict) and len(v["freq"]) > 0][0]
    f = d["freq"]
    return f, 2 * np.pi * f / d["kappa_c"], 2 * np.pi * f / d["kappa_i"]


def fit_sheet_inductance(sample, Cc):
    d = datasets[sample]
    w = d["w_um"] * 1e-6
    off = d["length_offset_um"] * 1e-6
    Cg, Lg, _, _ = geo["cpw_finite_thickness"](w=w, g=d["g_um"] * 1e-6, t=d["t_nm"] * 1e-9,
                                              eps_r=geo["eps_r"])
    N = d["num_squares"]

    def model(n, Ls):
        l = n * 5e-6 + off
        return 1 / (2 * np.sqrt((l * Cg + 2 * Cc) * (l * Lg + (l / w) * Ls)))

    p, _ = curve_fit(model, N, d["measured_frequencies"], p0=[0.5e-9],
                     sigma=d["frequency_errors"], absolute_sigma=True, maxfev=5000)
    lengths = N * 5e-6 + off
    return p[0], Cg, Lg, w, lengths


print(f"{'Sample':<9}{'Z_r':>7}{'Qc median':>11}{'Qc range':>22}{'Qi range':>22}"
      f"{'Cc (fF)':>14}{'pull df/f (%)':>18}{'L uncorr':>10}{'L corr':>9}{'change':>8}")
for sample in FOLDERS:
    f, Qc, Qi = load_quality_factors(sample)
    ok = (Qc > QC_VALID[0]) & (Qc < QC_VALID[1])
    L0, Cg, Lg, w, lengths = fit_sheet_inductance(sample, 0.0)
    L = L0
    for _ in range(6):                               # self-consistent Z_r
        Zr = np.sqrt((Lg + L / w) / Cg)
        Cc_each = np.sqrt(np.pi / (Zr * Z0 * Qc[ok])) / (2 * np.pi * f[ok])
        Cc = np.median(Cc_each)
        L = fit_sheet_inductance(sample, Cc)[0]
    spread = 1.4826 * np.median(np.abs(Cc_each - Cc))   # robust scatter between resonators
    pull = -Cc / (Cg * lengths) * 100
    print(f"{sample:<9}{Zr:>7.0f}{np.median(Qc[ok]):>11.0f}"
          f"{Qc[ok].min():>11.0f}-{Qc[ok].max():<10.0f}{Qi[ok].min():>11.0f}-{Qi[ok].max():<10.0f}"
          f"{Cc * 1e15:>7.2f} +- {spread * 1e15:<4.2f}"
          f"{pull.min():>9.2f} to {pull.max():<5.2f}"
          f"{L0 * 1e12:>10.1f}{L * 1e12:>9.1f}{(L / L0 - 1) * 100:>7.1f}%")
