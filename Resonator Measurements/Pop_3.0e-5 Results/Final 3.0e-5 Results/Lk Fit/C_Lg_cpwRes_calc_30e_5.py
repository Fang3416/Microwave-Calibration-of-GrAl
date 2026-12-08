import numpy as np
from scipy.stats import linregress
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ------------------------------------------------------------
# Physical constants (SI units)
# ------------------------------------------------------------
eps0 = 8.854_187_8128e-12  # vacuum permittivity [F/m]
mu0  = 4e-7 * np.pi        # vacuum permeability [H/m]
c    = 299_792_458.0       # speed of light [m/s]

# ------------------------------------------------------------
# Complete elliptic integral of the first kind, K(k)
# (k is the modulus; most libraries use m = k^2 as argument)
# ------------------------------------------------------------
try:
    # SciPy version
    from scipy.special import ellipk as _ellipk

    def K(k):
        k = np.asarray(k, dtype=float)
        m = k**2
        return _ellipk(m)

except ImportError:
    # Fallback to mpmath if SciPy is not available
    from mpmath import ellipk as _ellipk

    def K(k):
        k = float(k)
        m = k**2
        return float(_ellipk(m))


# ------------------------------------------------------------
# Zero-thickness CPW: per-unit-length C, L, Z0, v
# following Eqs. (B1), (B2), (B4), (B5)
# ------------------------------------------------------------
def cpw_zero_thickness(w, g, eps_r):
    """
    CPW with zero conductor thickness.

    Parameters
    ----------
    w : float
        Center conductor width [m]
    g : float
        Gap between center conductor and ground planes [m]
    eps_r : float
        Relative permittivity of substrate

    Returns
    -------
    C0 : float
        Capacitance per unit length [F/m]
    L0 : float
        Inductance per unit length [H/m]
    Z0 : float
        Characteristic impedance [ohm]
    v0 : float
        Phase velocity [m/s]
    """
    k0 = w / (w + 2 * g)
    k0p = np.sqrt(1.0 - k0**2)

    # Eq. (B1): C = ((1 + eps_r)/2) * eps0 * 4 K(k0) / K(k0')
    C0 = ((1.0 + eps_r) / 2.0) * eps0 * 4.0 * K(k0) / K(k0p)

    # Eq. (B2): L = mu0 / 4 * K(k0') / K(k0)
    L0 = mu0 / 4.0 * K(k0p) / K(k0)

    # Eq. (B4) and (B5) equivalents:
    Z0 = np.sqrt(L0 / C0)
    v0 = 1.0 / np.sqrt(L0 * C0)

    return C0, L0, Z0, v0


# ------------------------------------------------------------
# Finite-thickness corrections: Cg, Lg (per-unit-length)
# Eqs. (B6), (B7) plus helper functions d(t), u1(t), u2(t)
#
# Interpretation:
# - k0 as in zero-thickness case
# - kt  from u1(t), u2(t)
# - k_{t/2} from u1(t/2), u2(t/2) for Lg
# ------------------------------------------------------------
def _d(t):
    return 2.0 * t / np.pi


def _u1(w, g, t):
    d = _d(t)
    return (
        w / 2.0
        + d / 2.0
        + (3.0 * np.log(2.0) / 2.0) * d
        - d / 2.0 * np.log(2.0 * d / w)
        + d / 2.0 * np.log(g / (w + g))
    )


def _u2(w, g, t):
    d = _d(t)
    return (
        w / 2.0
        + g
        - d / 2.0
        - (3.0 * np.log(2.0) / 2.0) * d
        + d / 2.0 * np.log(2.0 * d / (w + 2.0 * g))
        + d / 2.0 * np.log(g / (w + g))
    )


def G(w, g, t):
    """
    Helper function G(w, g, t) from arXiv:2508.03873.

    Parameters
    ----------
    w : float
        Center conductor width [m]
    g : float
        Gap between center conductor and ground planes [m]
    t : float
        Metal film thickness [m]

    Returns
    -------
    G_val : float
        Dimensionless function G(w, g, t).
    """
    w = float(w)
    g = float(g)
    t = float(t)

    # Zero-thickness modulus
    k0 = w / (w + 2.0 * g)
    k0p_sq = 1.0 - k0**2   # k0'^2

    K0 = K(k0)             # uses your K(k) wrapper above

    # Prefactor: 1 / [2 k0'^2 K^2(k0)]
    prefactor = 1.0 / (2.0 * k0p_sq * K0**2)

    # Bracketed terms:
    term1 = -np.log(t / (4.0 * w))
    term2 = -(w / (w + 2.0 * g)) * np.log(t / (4.0 * (w + 2.0 * g)))
    term3 = 2.0 * (w + g) / (w + 2.0 * g) * np.log(g / (w + g))

    return prefactor * (term1 + term2 + term3)


def cpw_finite_thickness(w, g, t, eps_r):
    """
    CPW with finite conductor thickness.

    Parameters
    ----------
    w : float
        Center conductor width [m]
    g : float
        Gap between center conductor and ground planes [m]
    t : float
        Metal film thickness [m]
    eps_r : float
        Relative permittivity of substrate

    Returns
    -------
    Cg : float
        Capacitance per unit length with finite-thickness correction [F/m]
        (Eq. (B6))
    Lg : float
        Inductance per unit length with finite-thickness correction [H/m]
        (Eq. (B7))
    Zg : float
        Characteristic impedance including finite-thickness corrections [ohm]
    vg : float
        Phase velocity including finite-thickness corrections [m/s]
    """

    # Zero-thickness modulus
    k0 = w / (w + 2.0 * g)
    k0p = np.sqrt(1.0 - k0**2)

    # Finite-thickness modulus for Cg (using t)
    kt = _u1(w, g, t) / _u2(w, g, t)
    ktp = np.sqrt(1.0 - kt**2)

    # Modulus evaluated at t/2, used in Lg (k_{t/2})
    kt2 = _u1(w, g, t / 2.0) / _u2(w, g, t / 2.0)
    kt2p = np.sqrt(1.0 - kt2**2)

    # Eq. (B6):
    # Cg = eps0 * [ 2 K(kt)/K(kt') + eps_r * 2 K(k0)/K(k0') ]
    Cg = eps0 * (
        2.0 * K(kt) / K(ktp)
        + eps_r * 2.0 * K(k0) / K(k0p)
    )

    # Eq. (B7) with k_{t/2}
    # Lg = mu0/4 * K(k'_{t/2}) / K(k_{t/2})
    Lg = mu0 / 4.0 * K(kt2p) / K(kt2)

    Zg = np.sqrt(Lg / Cg)
    vg = 1.0 / np.sqrt(Lg * Cg)

    return Cg, Lg, Zg, vg


# ------------------------------------------------------------
# Example usage (numbers from your text, in SI units)
# ------------------------------------------------------------
if __name__ == "__main__":
    # Geometry from the paper:
    w_um = 5.0      # micrometers
    g_um = 30.0      # micrometers
    t_nm = 20.0      # nanometers

    # Convert to meters
    w = w_um * 1e-6
    g = g_um * 1e-6
    t = t_nm * 1e-9

    # Example substrate (e.g. high-resistivity Si ~ 11.45)
    eps_r = 11.45

    C0, L0, Z0, v0 = cpw_zero_thickness(w, g, eps_r)
    Cg, Lg, Zg, vg = cpw_finite_thickness(w, g, t, eps_r)

    print("Zero-thickness:")
    print(f"  C0 = {C0:.4e} F/m")
    print(f"  L0 = {L0:.4e} H/m")
    print(f"  Z0 = {Z0:.3f} ohm")
    print(f"  v0 = {v0:.4e} m/s")

    print("\nFinite thickness:")
    print(f"  Cg = {Cg:.4e} F/m")
    print(f"  Lg = {Lg:.4e} H/m")
    print(f"  Zg = {Zg:.3f} ohm")
    print(f"  vg = {vg:.4e} m/s")
    
    
#%%
# Written in MKS

def freq_fit(num_squares, sheet_inductance):

    Cg = 8.7720e-11
    Lg = 7.8746e-07
    #lengths = np.array([260, 250, 240, 230, 220, 210, 200, 190])*5*1e-6
    lengths = np.array([290, 280, 270, 260, 250, 240, 230, 220])*5*1e-6
    capacitances = lengths*Cg
    geometric_inductances = lengths*Lg

    #fitted_frequencies = 1/(2*np.pi*np.sqrt(capacitances*(num_squares*sheet_inductance + geometric_inductances)))
    fitted_frequencies = 1/(2*np.sqrt(capacitances*(num_squares*sheet_inductance + geometric_inductances)))

    return fitted_frequencies


p0 = [0.24*1e-9]  # initial guess: sheet inductance [H/sq]

# For 3.0e-5 room temp resonators:
# measured_frequencies = np.array([5.25256, 5.44671, 5.61563, 5.83705, 6.07344, 6.31992, 6.60714, 6.91467])*1e9 #[Hz]
# frequency_errors = np.array([0.00002, 0.00001, 0.00005, 0.00001, 0.00001, 0.00006, 0.00015, 0.00374])* 1e9    # [Hz]

measured_frequencies = np.array([5.07851, 5.25226, 5.44645, 5.62097, 5.83666, 6.07312, 6.31983, 6.60714])*1e9 #[Hz]
frequency_errors = np.array([0.00001, 0.00002, 0.00001, 0.00001, 0.00001, 0.00001, 0.00006, 0.00015])* 1e9    # [Hz]

# Other option is to use error by giving some span - we will use that given by the fits 
#frequency_errors = np.array([80, 4, 30, 20, 20, 20, 200, 600])* 1e3    # [Hz]
#frequency_errors = np.array([10, 30, 30, 5, 5, 5, 5, 250])*1e6       # [Hz]
num_squares = np.array([290, 280, 270, 260, 250, 240, 230, 220])

# --- Weighted fit using frequency uncertainties ---
params, pcov = curve_fit(
    freq_fit,
    num_squares,
    measured_frequencies,
    p0=p0,
    sigma=frequency_errors,     # <-- use measurement errors as weights
    absolute_sigma=True,        # <-- makes pcov reflect your given sigmas
    maxfev=5000
)

sheet_inductance_fit = params[0]
sheet_inductance_fit_error = np.sqrt(np.diag(pcov))[0]

print(f"Fitted sheet inductance  = {sheet_inductance_fit*1e12:.5e} +- {sheet_inductance_fit_error*1e12:.3e} [pH/square]")

# Optional: goodness-of-fit (useful sanity check)
residuals = measured_frequencies - freq_fit(num_squares, sheet_inductance_fit)
chi2 = np.sum((residuals / frequency_errors)**2)
dof = len(measured_frequencies) - len(params)
red_chi2 = chi2 / dof
print(f"Reduced chi^2 = {red_chi2:.3f}")

# --- Plot with error bars ---
plt.figure()
plt.errorbar(
    num_squares,
    measured_frequencies * 1e-9,
    yerr=frequency_errors * 1e-9,
    fmt='.',
    label='Measured Frequency',
    color='red',
    capsize=3
)
plt.plot(
    num_squares,
    freq_fit(num_squares, sheet_inductance_fit) * 1e-9,
    label='Frequency with Analytical Lg and C',
    color='blue'
)
plt.xlabel("Num Squares")
plt.ylabel("Frequency [GHz]")
plt.legend()
plt.tight_layout()
plt.show()


G_val = G(w, g, t)

sheet_inductance_corr = sheet_inductance_fit / G_val
sheet_inductance_corr_err = sheet_inductance_fit_error / G_val

print("Correction with term G from paper: ")
print(f"G = {G_val:.6g}")
print(f"Corrected sheet inductance = {sheet_inductance_corr*1e12:.5e} "
      f"+- {sheet_inductance_corr_err*1e12:.3e} [pH/square]")
#sheet_inductance_fit = sheet_inductance_fit/G(w, g, t)
#print(sheet_inductance_fit)

#%%

# Now we will extract alpha: 

# measured_frequencies = np.array([5.25256, 5.44671, 5.61563, 5.83705, 6.07344, 6.31992, 6.60714, 6.91467])*1e9 #[Hz]

# lengths = np.array([290, 280, 270, 260, 250, 240, 230, 220])*5*1e-6
# capacitances = lengths*Cg
# geometric_inductances = lengths*Lg
# f_simulated = 1/(2*np.pi*np.sqrt(capacitances*(geometric_inductances)))

# alphas = 1 - (measured_frequencies/f_simulated)**2
Lg = 7.8746e-07
lengths = np.array([290, 280, 270, 260, 250, 240, 230, 220])*5*1e-6
geometric_inductances = lengths*Lg
sheet_inductance = sheet_inductance_corr*np.array([290, 280, 270, 260, 250, 240, 230, 220])
alphas = sheet_inductance/(sheet_inductance + geometric_inductances)

print("alphas: ", alphas)
print("Average alpha: ", np.mean(alphas))

# print(capacitances)
# print(geometric_inductances)

#%%

print("\n")
#sheet_inductance = 0.260*1e-9 # 0.240*1e-9
sheet_inductance = 0.3*1e-9
#new_lengths = np.array([160, 150, 140, 130, 120, 110, 100, 90])*5*1e-6 # This is good for 1nH to 10 nH 
new_lengths = np.array([260, 250, 240, 230, 220, 210, 200, 190])*5*1e-6
#new_lengths = np.array([290, 280, 270, 260, 250, 240, 230, 220])*5*1e-6
frequencies = 1/(2*np.sqrt((Cg)*(Lg + sheet_inductance/5e-6))*new_lengths)
#frequencies = 1/(2*np.sqrt((Cg*new_lengths**2 + 1e-15)*(Lg + sheet_inductance/5e-6)))
print("Lengths of Resonators: ", new_lengths*1e6, "microns")
print("Frequency: ", frequencies*1e-9, "GHz")
