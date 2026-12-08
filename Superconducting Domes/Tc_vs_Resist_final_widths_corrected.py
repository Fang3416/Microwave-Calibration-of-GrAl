import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, LogFormatterMathtext

#%%

# ------------------------------------------------------------
# Hall-bar geometry and width correction
# ------------------------------------------------------------
# The resistivities in pts_matrix were originally calculated with the DESIGN
# geometry of the Hall bar: 1500 um between the voltage pads and a 10 um width,
# i.e. 150 squares. The fabricated Hall bars are wider than drawn (lift-off), so
# the true number of squares is 1500 um / (measured width), and
#
#     rho_corrected = rho_design * (measured width / design width)
#
# Widths measured by SEM are entered per sample below. Samples that were not
# measured use DEFAULT_WIDTH_UM.
HALL_BAR_LENGTH_UM = 1500.0
DESIGN_WIDTH_UM = 10.0
DEFAULT_WIDTH_UM = 11.0     # assumed for room-temperature samples not measured by SEM
DEFAULT_THICKNESS_NM = 20.0 # nominal thickness, used where no profilometer value is given

# [label, resistivity with design 150 squares (micro-ohm cm), Tc (K), SEM width (um) or None]
# An optional fifth entry gives the Dektak thickness in nm.
#
# Samples A, B and C use the values of the Hall-bar table of the thesis
# (PPMS_final_curvefit_2_widths_modified.py): R(4 K) = 67098, 140203 and 708556 ohm,
# Dektak thickness 24, 23 and 22 nm, and the fitted midpoint Tc.
pts_matrix = [
    # Until 15 March 2026
    ["3.0e-5", 1073.567, 2.21, 11.5, 24.0],     # Sample A, width measured by SEM
    ["3.3e-5_p1", 2149.782, 2.11, 11.2, 23.0],  # Sample B, width measured by SEM
    ["3.4e-5", 10392.155, 1.72, None, 22.0],    # Sample C, Hall bar not measured

    # 19 April 2026
    ["2.5e-5", 126.77, 2.22, None],
    ["1.5e-5", 20.27, 1.91, None],
    ["2.7e-5", 197.98, 2.24, None],
    ["3.3e-5_p2", 387.6, 2.22, None],

    # 26 April 2026
    ["1.9e-5", 21.0, 1.95, None],
    ["3.3e-5_p3", 261.53, 2.26, None],
    ["1.8e-5", 24.12, 1.98, None],
    ["3.3e-5_p4", 263.22, 2.25, None],
    ["3.3e-5_p5", 224.8, 2.26, None],
    ["1.6e-5", 16.924, 1.91, None],
    ["1.7e-5", 20.04, 1.91, None],

    # 17 May 2026
    ["2.2e-5", 37.03, 2.07, None],
    ["2.3e-5", 48.882, 2.13, None],
    ["2.1e-5", 27.60, 2.03, None],
    ["2.2e-5", 41.91, 2.10, None],
    ["3.4e-5", 373.728, 2.24, None],
    ["3.2e-5", 285.053, 2.26, None],
    ["3.4e-5", 450.35, 2.18, None],
    ["3.4e-5", 441.95, 2.21, None],

    # 26 May 2026
    ["2.4e-5_p1", 88.42, 2.21, None],
    ["2.4e-5_p2", 80.2, 2.20, None],
    ["2.4e-5_p3", 68.29, 2.19, None],
    ["3.5e-5", 1146.89, 2.11, None],
]

# ------------------------------------------------------------
# Extract data
# ------------------------------------------------------------
labels = np.array([point[0] for point in pts_matrix])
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
# Sheet resistance
# ------------------------------------------------------------
thickness_m = thickness_nm * 1e-9   # per sample

# 1 micro-ohm cm = 1e-8 ohm m
resistivity_ohm_m = resistivity * 1e-8

# Sheet resistance in ohm/square
sheet_resistance = resistivity_ohm_m / thickness_m

# ------------------------------------------------------------
# BCS sheet kinetic inductance
# ------------------------------------------------------------
k_B = 1.380649e-23          # J/K
hbar = 1.054571817e-34      # J s

delta_0 = 1.76 * k_B * T_c  # J

# Sheet kinetic inductance in H/square
Lk_sheet_H = (
    hbar * sheet_resistance
    / (np.pi * delta_0)
)

# Convert to pH/square
Lk_sheet_pH = Lk_sheet_H * 1e12

# ------------------------------------------------------------
# Print results
# ------------------------------------------------------------
print(
    f"{'Sample':<14}"
    f"{'width (um)':>12}"
    f"{'squares':>10}"
    f"{'rho design':>14}"
    f"{'rho (uOhm cm)':>16}"
    f"{'Tc (K)':>10}"
    f"{'Rs (Ohm/sq)':>16}"
    f"{'Lk (pH/sq)':>16}"
)

for label, w, nsq, rho0, rho, tc, rs, lk in zip(
    labels,
    hall_bar_width_um,
    num_squares,
    resistivity_design,
    resistivity,
    T_c,
    sheet_resistance,
    Lk_sheet_pH
):
    print(
        f"{label:<14}"
        f"{w:>12.2f}"
        f"{nsq:>10.1f}"
        f"{rho0:>14.3f}"
        f"{rho:>16.3f}"
        f"{tc:>10.3f}"
        f"{rs:>16.3f}"
        f"{lk:>16.3f}"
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
    loc="upper left"
)

plt.tight_layout()
# fig.savefig("Tc_vs_Resist_Graph_GrAl.pdf")
plt.show()