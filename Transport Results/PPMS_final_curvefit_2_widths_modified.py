#%%

import os
from io import StringIO

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ------------------------------------------------------------
# Constants / assumptions
# ------------------------------------------------------------
HALL_BAR_LENGTH_UM = 1500.0
HALL_BAR_WIDTHS_UM = {
    "Sample A": 11.5,
    "Sample B": 11.2,
    "Sample C": 11.0, 
    "Sample D": 7.8,
    "Sample E": 7.8,
    "Sample F": 7.4,
}
TO_uOHM_CM = 1e8  # (ohm*m) -> (micro-ohm*cm)
HBAR = 1.054_571_817e-34  # reduced Planck constant [J s]
K_B = 1.380_649e-23       # Boltzmann constant [J/K]
BCS_GAP_RATIO = 1.764     # Delta_0 / (k_B Tc), weak-coupling BCS

# Temperature range used for fitting
FIT_T_MIN = 0.05
FIT_T_MAX = 4.1

# For the reported "4 K" resistance, use the measured point at the
# greatest temperature strictly below this value.
RESISTANCE_REPORT_T_MAX = 4.1

# (label, filename, resistance column, film thickness in nm)
datasets = [
    (
        "Sample A", # "Room Temp Ox 3.0e-5"
        "Aron_etoDR_3.0e5_20_01_2026.dat",
        "Resistance Ch2 (Ohms)",
        24,
    ),
    (
        "Sample B", # Room Temp Ox 3.3e-5
        "Aron_ETO_3.3e5_3.3e5_24_08_2026.dat",
        "Resistance Ch2 (Ohms)",
        23,
    ),
    (
        "Sample C", # Room Temp Ox 3.4e-5
        "Aron_eto_15_03_2026_34e5.dat",
        "Resistance Ch2 (Ohms)",
        22,
    ),
    (
        "Sample D", # Cooled Ox 6.6e-6
        "Aron_ETO_Ch16.7e-6_Ch26.9e-6_bottom_cooled_19_08_2026.dat",
        "Resistance Ch1 (Ohms)",
        96,
    ),
    (
        "Sample E", # Cooled Ox 6.9e-6
        "Aron_ETO_Ch16.7e-6_Ch26.9e-6_bottom_cooled_19_08_2026.dat",
        "Resistance Ch2 (Ohms)",
        98,
    ),
    (
        "Sample F", # Cooled Ox 7.1e-6
        "Aron_ETO_7.1e-6_7.1e-6_cooled_attempt2_24_08_2026.dat",
        "Resistance Ch2 (Ohms)",
        99,
    ),
]


def read_ppms_dat(filepath):
    """
    Read a PPMS-style .dat file where the CSV data begins
    after the line containing '[Data]'.
    """
    with open(filepath, "r") as f:
        lines = f.readlines()

    start_idx = next(
        i for i, line in enumerate(lines)
        if "[Data]" in line
    ) + 1

    data_str = "".join(lines[start_idx:])

    df = pd.read_csv(StringIO(data_str), delimiter=",")
    df.columns = df.columns.str.strip()

    return df


def resistivity_uohm_cm(resistance_ohm, film_thickness_nm, num_squares):
    """
    Convert measured resistance to resistivity in micro-ohm*cm.
    """
    sheet_resistance = resistance_ohm / num_squares
    film_thickness_m = film_thickness_nm * 1e-9
    rho_ohm_m = sheet_resistance * film_thickness_m

    return rho_ohm_m * TO_uOHM_CM


def sheet_kinetic_inductance_pH(sheet_resistance_ohm, Tc_K):
    """
    Calculate the zero-temperature sheet kinetic inductance using
    the dirty-limit BCS/Mattis-Bardeen approximation:

        Lk_square(0) = hbar*R_square / (pi*Delta_0)
        Delta_0 = 1.764*k_B*Tc

    Returns Lk_square in pH/square.
    """
    delta_0_J = BCS_GAP_RATIO * K_B * Tc_K
    Lk_square_H = (
        HBAR * sheet_resistance_ohm
        / (np.pi * delta_0_J)
    )

    return Lk_square_H * 1e12


# ------------------------------------------------------------
# Transition model
# ------------------------------------------------------------
def transition_model(T, Tc, width, rho_res, rho_n_at_Tc, slope):
    """
    Broad superconducting transition with a locally linear
    normal-state resistivity.

    Parameters
    ----------
    Tc : float
        50% transition midpoint [K].
    width : float
        Logistic transition-width parameter [K].
    rho_res : float
        Low-temperature residual resistivity [micro-ohm cm].
    rho_n_at_Tc : float
        Extrapolated normal-state resistivity at Tc.
    slope : float
        Local normal-state slope d(rho_n)/dT.
    """
    rho_normal = rho_n_at_Tc + slope * (T - Tc)

    superconducting_fraction = 1.0 / (
        1.0 + np.exp(-(T - Tc) / width)
    )

    return (
        rho_res
        + (rho_normal - rho_res) * superconducting_fraction
    )


def estimate_initial_parameters(T, rho):
    """
    Construct initial guesses for nonlinear fitting.
    """
    order = np.argsort(T)
    T = T[order]
    rho = rho[order]

    n_edge = max(3, len(T) // 10)

    rho_low = np.nanmedian(rho[:n_edge])
    rho_high = np.nanmedian(rho[-n_edge:])

    midpoint = rho_low + 0.5 * (rho_high - rho_low)
    Tc_guess = T[np.nanargmin(np.abs(rho - midpoint))]

    width_guess = 0.1

    # Estimate normal-state slope from highest-temperature points
    if n_edge >= 2:
        slope_guess = np.polyfit(
            T[-n_edge:],
            rho[-n_edge:],
            1,
        )[0]
    else:
        slope_guess = 0.0

    rho_n_at_Tc_guess = rho_high + slope_guess * (
        Tc_guess - T[-1]
    )

    return [
        Tc_guess,
        width_guess,
        max(0.0, rho_low),
        max(rho_n_at_Tc_guess, rho_low),
        slope_guess,
    ]


def characteristic_temperatures(Tc, width):
    """
    Calculate the temperatures at 10%, 50%, and 90% of the
    fitted logistic transition.

    For f = 1 / (1 + exp(-(T-Tc)/width)):

        T_f = Tc + width*ln(f/(1-f))
    """
    T10 = Tc + width * np.log(0.10 / 0.90)
    T50 = Tc
    T90 = Tc + width * np.log(0.90 / 0.10)

    return T10, T50, T90


def fit_transition(T, rho):
    """
    Fit one resistive transition.
    """
    finite = np.isfinite(T) & np.isfinite(rho)
    T = T[finite]
    rho = rho[finite]

    order = np.argsort(T)
    T = T[order]
    rho = rho[order]

    p0 = estimate_initial_parameters(T, rho)

    rho_range = np.ptp(rho)
    if rho_range == 0:
        rho_range = max(np.abs(np.mean(rho)), 1.0)

    lower_bounds = [
        T.min(),              # Tc
        1e-4,                 # width
        -0.2 * rho_range,     # rho_res
        -0.2 * rho_range,     # rho_n_at_Tc
        -10.0 * rho_range,    # slope
    ]

    upper_bounds = [
        T.max(),                  # Tc
        T.max() - T.min(),        # width
        2.0 * np.max(rho),        # rho_res
        3.0 * np.max(rho),        # rho_n_at_Tc
        10.0 * rho_range,         # slope
    ]

    popt, pcov = curve_fit(
        transition_model,
        T,
        rho,
        p0=p0,
        bounds=(lower_bounds, upper_bounds),
        maxfev=100000,
    )

    parameter_errors = np.sqrt(np.diag(pcov))

    return popt, parameter_errors


# ------------------------------------------------------------
# Plot and fit all datasets
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6))

fit_results = []

for label, filename, rcol, thickness_nm in datasets:

    width_um = HALL_BAR_WIDTHS_UM[label]
    num_squares = HALL_BAR_LENGTH_UM / width_um

    file_path = os.path.join(
        os.path.dirname(__file__),
        filename,
    )

    df = read_ppms_dat(file_path)

    T = pd.to_numeric(
        df["Temperature (K)"],
        errors="coerce",
    ).to_numpy()

    R = pd.to_numeric(
        df[rcol],
        errors="coerce",
    ).to_numpy()

    # Remove first four points, matching your original code
    # T = T[4:]
    # R = R[4:]

    # Remove invalid values and apply the temperature range
    mask = (
        np.isfinite(T)
        & np.isfinite(R)
        & (T >= FIT_T_MIN)
        & (T <= FIT_T_MAX)
    )

    T = T[mask]
    R = R[mask]

    rho = resistivity_uohm_cm(R, thickness_nm, num_squares)

    # Report the resistance at the highest measured temperature below 4.1 K.
    # This avoids requiring the dataset to contain a point at exactly 4.000 K.
    below_report_limit = np.flatnonzero(
        T < RESISTANCE_REPORT_T_MAX
    )

    print(f"\n{label}")
    print(f"  Hall-bar length    = {HALL_BAR_LENGTH_UM:g} microns")
    print(f"  Hall-bar width     = {width_um:g} microns")
    print(f"  Number of squares  = {num_squares:.6f}")

    T_near_4K = np.nan
    R_near_4K = np.nan
    sheet_R_near_4K = np.nan
    rho_near_4K = np.nan

    if below_report_limit.size > 0:
        report_index = below_report_limit[
            np.argmax(T[below_report_limit])
        ]

        T_near_4K = T[report_index]
        R_near_4K = R[report_index]
        sheet_R_near_4K = R_near_4K / num_squares
        rho_near_4K = rho[report_index]

        print(
            f"  Selected 4 K point: T = {T_near_4K:.6f} K"
        )
        print(f"  Resistance         = {R_near_4K:.6f} ohm")
        print(
            f"  Sheet resistance   = "
            f"{sheet_R_near_4K:.6f} ohm/square"
        )
        print(
            f"  Resistivity        = "
            f"{rho_near_4K:.6f} micro-ohm cm"
        )
    else:
        print(
            "  No finite resistance point was found below "
            f"{RESISTANCE_REPORT_T_MAX} K."
        )

    # Sort by increasing temperature
    order = np.argsort(T)
    T = T[order]
    rho = rho[order]

    # Plot measured data
    data_line, = ax.plot(
        T,
        rho,
        marker="o",
        markersize=4,
        linestyle="none",
        alpha=0.75,
        label=label,
    )

    color = data_line.get_color()

    try:
        popt, perr = fit_transition(T, rho)

        Tc, width, rho_res, rho_n_Tc, slope = popt
        Tc_error = perr[0]
        width_error = perr[1]

        T10, T50, T90 = characteristic_temperatures(
            Tc,
            width,
        )

        transition_width_10_90 = T90 - T10

        Lk_sheet_pH = sheet_kinetic_inductance_pH(
            sheet_R_near_4K,
            Tc,
        )

        # Smooth fitted curve
        T_fit = np.linspace(T.min(), T.max(), 1000)

        rho_fit = transition_model(
            T_fit,
            *popt,
        )

        ax.plot(
            T_fit,
            rho_fit,
            color=color,
            linewidth=2,
            linestyle="-",
        )

        # Mark fitted Tc
        rho_at_Tc = transition_model(
            np.array([Tc]),
            *popt,
        )[0]

        ax.plot(
            Tc,
            rho_at_Tc,
            marker="x",
            color=color,
            markersize=9,
            markeredgewidth=2,
        )

        fit_results.append(
            {
                "Dataset": label,
                "Hall_bar_length_um": HALL_BAR_LENGTH_UM,
                "Hall_bar_width_um": width_um,
                "Number_of_squares": num_squares,
                "Tc_50_percent_K": Tc,
                "Tc_fit_error_K": Tc_error,
                "T10_K": T10,
                "T90_K": T90,
                "Transition_width_10_90_K": transition_width_10_90,
                "Logistic_width_K": width,
                "Logistic_width_error_K": width_error,
                "Residual_resistivity_uohm_cm": rho_res,
                "Normal_resistivity_at_Tc_uohm_cm": rho_n_Tc,
                "Normal_state_slope_uohm_cm_per_K": slope,
                "Selected_resistance_temperature_K": T_near_4K,
                "Resistance_near_4K_ohm": R_near_4K,
                "Sheet_resistance_near_4K_ohm_per_square": sheet_R_near_4K,
                "Sheet_kinetic_inductance_pH_per_square": Lk_sheet_pH,
            }
        )

        print(f"  Tc midpoint = {Tc:.4f} ± {Tc_error:.4f} K")
        print(f"  T10         = {T10:.4f} K")
        print(f"  T90         = {T90:.4f} K")
        print(
            f"  ΔTc(10–90%) = "
            f"{transition_width_10_90:.4f} K"
        )
        print(
            f"  Lk sheet     = {Lk_sheet_pH:.1f} pH/square"
        )

    except (RuntimeError, ValueError) as error:
        print(f"\nFit failed for {label}: {error}")


# ------------------------------------------------------------
# Graph formatting
# ------------------------------------------------------------
ax.set_xlabel("Temperature (K)", fontsize=20)
ax.set_ylabel(
    r"Resistivity ($\mu\Omega\,\mathrm{cm}$)",
    fontsize=20,
)
# ax.set_title(
#     "Granular-Aluminum Resistive Transitions",
#     fontsize=15,
# )

ax.set_xlim(FIT_T_MIN, 4.1)
ax.tick_params(axis="both", labelsize=12)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=15)

fig.tight_layout()
plt.show()


# ------------------------------------------------------------
# Display and save fitted transition temperatures
# ------------------------------------------------------------
results_df = pd.DataFrame(fit_results)

if not results_df.empty:
    print("\n\nFitted transition results:")
    print(
        results_df[
            [
                "Dataset",
                "Number_of_squares",
                "Tc_50_percent_K",
                "Tc_fit_error_K",
                "T10_K",
                "T90_K",
                "Transition_width_10_90_K",
                "Sheet_resistance_near_4K_ohm_per_square",
                "Sheet_kinetic_inductance_pH_per_square",
            ]
        ].to_string(index=False)
    )

    output_path = os.path.join(
        os.path.dirname(__file__),
        "granular_aluminum_Tc_fit_results.csv",
    )

    results_df.to_csv(output_path, index=False)

    print(f"\nResults saved to:\n{output_path}")
