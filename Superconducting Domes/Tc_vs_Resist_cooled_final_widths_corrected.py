#%%

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, LogFormatterMathtext

#%%

# Cooled GrAl Dome Points
# All bottom gauge pressures.
# This assumes that the thicknesses are correct.

# ------------------------------------------------------------
# Hall-bar geometry and width correction
# ------------------------------------------------------------
# The resistivities in pts_matrix were originally calculated with the DESIGN
# geometry of the Hall bar: 1500 um between the voltage pads and a 10 um width,
# i.e. 150 squares. The fabricated Hall bars are narrower than drawn (wet etch),
# so the true number of squares is 1500 um / (measured width), and
#
#     rho_corrected = rho_design * (measured width / design width)
#
# Widths measured by SEM are entered per sample below. Samples that were not
# measured use DEFAULT_WIDTH_UM.
HALL_BAR_LENGTH_UM = 1500.0
DESIGN_WIDTH_UM = 10.0
DEFAULT_WIDTH_UM = 7.5      # assumed for cooled samples not measured by SEM
DEFAULT_THICKNESS_NM = 100.0  # nominal thickness, used where no profilometer value is given

# [pressure, resistivity with design 150 squares (micro-ohm cm), Tc (K), SEM width (um) or None]
# An optional fifth entry gives the Dektak thickness in nm.
#
# Samples D, E and F use the values of the Hall-bar table of the thesis
# (PPMS_final_curvefit_2_widths_modified.py): R(4 K) = 483585, 331939 and 100986 ohm,
# Dektak thickness 96, 98 and 99 nm, and the fitted midpoint Tc.
pts_matrix = [
    # Until 15 March 2026
    ["3.8e-6", 214.99, 3.02, None],
    ["4.2e-6", 138.9, 2.86, None],
    ["5.0e-6", 171.59, 2.96, None],
    ["7.5e-6", 361.41, 3.02, None],     # Sample G
    ["8.8e-6", 950.73, 2.89, None],
    ["6.6e-6", 30949.43, 1.76, 7.8, 96.0],   # Sample D, width measured by SEM
    ["6.9e-6", 21686.66, 1.78, 7.8, 98.0],   # Sample E, width measured by SEM
    ["7.1e-6", 6665.05, 2.36, 7.4, 99.0],    # Sample F, width measured by SEM

    # Insulating samples cannot be included because their
    # normal-state resistance is not defined here.
    # ["8.6e-6", ..., ...],
    # ["9.1e-6", ..., ...],
]

# ------------------------------------------------------------
# Extract data
# ------------------------------------------------------------
pressures = np.array(
    [float(point[0]) for point in pts_matrix]
)

resistivity_design = np.array(
    [point[1] for point in pts_matrix],
    dtype=float
)  # micro-ohm cm, calculated with the design 150 squares

T_c = np.array(
    [point[2] for point in pts_matrix],
    dtype=float
)  # K

hall_bar_width_um = np.array(
    [DEFAULT_WIDTH_UM if point[3] is None else point[3] for point in pts_matrix],
    dtype=float
)

thickness_nm = np.array(
    [point[4] if len(point) > 4 else DEFAULT_THICKNESS_NM for point in pts_matrix],
    dtype=float
)

num_squares = HALL_BAR_LENGTH_UM / hall_bar_width_um

# Width-corrected resistivity (micro-ohm cm)
resistivity = resistivity_design * (hall_bar_width_um / DESIGN_WIDTH_UM)

# ------------------------------------------------------------
# Sheet resistance for a 100 nm film
# ------------------------------------------------------------
thickness_m = thickness_nm * 1e-9   # per sample

# 1 micro-ohm cm = 1e-8 ohm m
resistivity_ohm_m = resistivity * 1e-8

# Sheet resistance in ohms/square
sheet_resistance = resistivity_ohm_m / thickness_m

# For a 100 nm film:
# R_sheet [ohm/sq] = 0.1 * resistivity [micro-ohm cm]

# ------------------------------------------------------------
# BCS sheet kinetic inductance
# ------------------------------------------------------------
k_B = 1.380649e-23       # Boltzmann constant [J/K]
hbar = 1.054571817e-34   # Reduced Planck constant [J s]

delta_0 = 1.76 * k_B * T_c

# Sheet kinetic inductance [H/square]
Lk_sheet_H = (
    hbar * sheet_resistance
    / (np.pi * delta_0)
)

# Convert from H/square to pH/square
Lk_sheet_pH = Lk_sheet_H * 1e12

# ------------------------------------------------------------
# Print calculated results
# ------------------------------------------------------------
print(
    f"{'Pressure':<14}"
    f"{'width (um)':>12}"
    f"{'squares':>10}"
    f"{'rho design':>14}"
    f"{'rho (uOhm cm)':>16}"
    f"{'Tc (K)':>10}"
    f"{'Rs (Ohm/sq)':>16}"
    f"{'Lk (pH/sq)':>16}"
)

for pressure, w, nsq, rho0, rho, tc, rs, lk in zip(
    pressures,
    hall_bar_width_um,
    num_squares,
    resistivity_design,
    resistivity,
    T_c,
    sheet_resistance,
    Lk_sheet_pH
):
    print(
        f"{pressure:<14.2e}"
        f"{w:>12.2f}"
        f"{nsq:>10.1f}"
        f"{rho0:>14.2f}"
        f"{rho:>16.2f}"
        f"{tc:>10.2f}"
        f"{rs:>16.2f}"
        f"{lk:>16.2f}"
    )

# ------------------------------------------------------------
# Plot Tc and sheet kinetic inductance
# ------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(8, 5.5))

dark_blue = "#003366"
dark_red = "#9B1C1C"

# Tc on the left y-axis
tc_plot = ax1.plot(
    resistivity,
    T_c,
    linestyle="none",
    marker="o",
    markersize=7,
    color=dark_blue,
    label=r"$T_c$"
)

ax1.set_xscale("log")

ax1.set_xlabel(
    r"Resistivity ($\mu\Omega\cdot\mathrm{cm}$)",
    fontsize=20
)

ax1.set_ylabel(
    r"$T_c$ (K)",
    color=dark_blue,
    fontsize=20
)

ax1.tick_params(
    axis="x",
    labelsize=14
)

ax1.tick_params(
    axis="y",
    labelsize=14,
    labelcolor=dark_blue
)

ax1.xaxis.set_major_locator(
    LogLocator(base=10)
)

ax1.xaxis.set_major_formatter(
    LogFormatterMathtext(base=10)
)

ax1.grid(
    True,
    which="both",
    alpha=0.35
)

# Kinetic inductance on the right y-axis
ax2 = ax1.twinx()

lk_plot = ax2.plot(
    resistivity,
    Lk_sheet_pH,
    linestyle="none",
    marker="s",
    markersize=7,
    color=dark_red,
    label=r"$L_{k,\mathrm{sheet}}$"
)

ax2.set_ylabel(
    r"$L_{k,\mathrm{sheet}}$ (pH/sq)",
    color=dark_red,
    fontsize=20
)

ax2.tick_params(
    axis="y",
    labelsize=14,
    labelcolor=dark_red
)

# Combined legend in the top-left corner
plots = tc_plot + lk_plot
legend_labels = [plot.get_label() for plot in plots]

ax1.legend(
    plots,
    legend_labels,
    loc="center left"
)

plt.tight_layout()
# fig.savefig("Tc_vs_Resist_Graph_GrAl_Cooled.pdf")
plt.show()