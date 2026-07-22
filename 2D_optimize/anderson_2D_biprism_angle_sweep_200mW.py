

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

# Keep each worker from oversubscribing internal math-library threads.
# Multiprocessing gives parallelism across realizations; each process should not
# also try to use all CPU threads internally.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, fftfreq

# ============================================================
# USER SWITCHES
# ============================================================

# MATLAB-faithful defaults:
USE_MATLAB_EULER_NONLINEAR = False
USE_RK4_UNDEPLETED_NONLINEAR = True       # set True only later, when relaxing assumptions
SIGNAL_INIT_ZERO = False                   # MATLAB exact is False for freq=3
USE_PUMP_DEPLETION = False                 # MATLAB exact is False

# propagate3 unknown sign convention.
# Standard paraxial propagation usually uses -1 with exp(-i Kperp^2 dz / 2k).
# If comparison to MATLAB looks wrong, try +1.
PROPAGATION_SIGN = -1.0

# Run settings from MATLAB
N_REALIZATION = 300                          # MATLAB: Nrealization = 2
# For quick testing, set this lower, e.g. 3-10. For final statistics keep 300.

# Multiprocessing over independent DISORDERED realizations.
# Your CPU has 8 physical cores / 16 logical processors. Start with 8 workers.
# If RAM gets high or the PC feels frozen, reduce to 4-6.
# If CPU usage is modest and RAM is fine, try 10-12.
USE_MULTIPROCESSING = True
N_WORKERS = 4

FREQ = 3                                   # MATLAB: freq = 3
FRAME_RATIO = 100                          # MATLAB: frame_ratio = 100
SUMTO = 10                                 # kept for naming/compatibility

# Diagnostics / plotting
PLOT_DIAGNOSTICS = True
SAVE_FIGURES = True
SAVE_NPZ = True
SHOW_FIGURES_AT_END = False


# Fourier-plane double circular filter, applied immediately after diffuser
USE_DOUBLE_CIRCULAR_FILTER = True
DOUBLE_FILTER_RADIUS = 0.12e-3
DOUBLE_FILTER_PEAK_SIDE = "x_positive"  # x_positive, x_negative, y_positive, y_negative

# To avoid huge memory, you can set STORE_COMPLEX_FRAMES=False. MATLAB stores complex frames.
STORE_COMPLEX_FRAMES = False  # optimized: True costs lots of RAM and is usually not needed for final graphs

# Number of pump/idler/signal snapshots along crystal for extra diagnostic figures
N_SNAPSHOTS_ALONG_CRYSTAL = 8

# RNG seed. MATLAB rand/randn will not match exactly unless you also match MATLAB RNG algorithm.
# This gives reproducible Python disorder.
RNG_SEED_BASE = 13245

# ============================================================
# PHYSICAL CONSTANTS AND MATLAB AXES
# ============================================================

c = 2.99792458e8
EPS0 = 8.854187817e-12
HBAR = 1.054571800e-34

d33 = 16.9e-12 / np.sqrt(1.05)
T_C = 58.0

# MATLAB axes
dz = 10e-6
dx = 5e-6
dy = 5e-6
MaxX = 0.5e-3
MaxY = 0.5e-3
x = np.arange(-MaxX, MaxX, dx)
y = np.arange(-MaxY, MaxY, dy)
X, Y = np.meshgrid(x, y, indexing="xy")
Ny, Nx = X.shape
extent_mm = [x[0] * 1e3, x[-1] * 1e3, y[0] * 1e3, y[-1] * 1e3]

# Wavelengths
lambda_i = 1550e-9
lambda_p = 1064.5e-9
lambda_s = (lambda_i * lambda_p) / (lambda_i + lambda_p)

# Beam waists
w0_p = 450e-6
w0_i = 30e-6
w0_s = 30e-6

# Biprism parameters (2D case; replaces axicon)
n_biprism = 1.4496
alpha_angle = 1.0
alpha = alpha_angle * np.pi / 180.0
BIPRISM_AXIS = "x"  # 2D/biprism: phase proportional to |x|; use "y" for |y|
thickness = 5.2e-3
n_p_before_axicon = 1.0

# Lenses in GenerateSpecklesPattern call
f1 = 25e-3
f2 = 25e-3
AXICON_FREE_PROP_DISTANCE = 0e-3

# Laser power / biprism angle sweep
# Requested scan:
#   - fixed pump average power = 200 mW
#   - biprism angle alpha_angle = 0.5, 0.6, ..., 2.0 degrees
repetition_rate = 100.0
pulse_width = 1.3e-9
FIXED_AVERAGE_POWER_W = 200e-3
BIPRISM_ANGLE_DEG_VEC = np.round(np.arange(0.5, 2.0 + 1e-12, 0.1), 1)
FIXED_PEAK_POWER_W = float(0.9 * 0.97 * FIXED_AVERAGE_POWER_W / (repetition_rate * pulse_width))

# Crystal z axis
MaxZ = 12.5e-3
z = np.arange(-MaxZ, MaxZ, dz)
Nz = len(z)
z_axis = z[::FRAME_RATIO]
FocusZ = -MaxZ
OUT_DIR = Path(f"2D_biprism_angle_sweep_Pavg=200mW_dx={dx}_real={N_REALIZATION}_with_filter")
# ============================================================
# KTP KATO REFRACTIVE INDEX
# ============================================================

def dn_dt_ktp_kato(lambda_um: float, direction: str) -> float:
    d = direction.lower()
    lam = float(lambda_um)

    if d == "x":
        if lam < 0.43 or lam > 1.58:
            raise ValueError("lambda not in allowed range for x (0.43..1.58 um)")
        return (0.1717 / lam**3 - 0.5353 / lam**2 + 0.8416 / lam + 0.1627) * 1e-5

    if d == "y":
        if lam < 0.43 or lam > 1.58:
            raise ValueError("lambda not in allowed range for y (0.43..1.58 um)")
        return (0.1997 / lam**3 - 0.4063 / lam**2 + 0.5154 / lam + 0.5425) * 1e-5

    if d == "z":
        if (lam > 0.53) and (lam < 1.57):
            return (0.9221 / lam**3 - 2.9220 / lam**2 + 3.6677 / lam - 0.1897) * 1e-5
        if (lam > 1.32) and (lam < 3.53):
            return (-0.5523 / lam + 3.3920 - 1.7101 * lam + 0.3424 * lam**2) * 1e-5
        raise ValueError("lambda not in allowed range for z")

    raise ValueError("invalid direction; use x,y,z")


def n_ktp_kato(direction: str, lambda_um: float, temp_c: float) -> float:
    d = direction.lower()
    lam = float(lambda_um)
    T = float(temp_c)

    nx = np.sqrt(3.291 + 0.04140 / (lam**2 - 0.03978) + 9.35522 / (lam**2 - 31.45571))
    ny = np.sqrt(3.45018 + 0.04341 / (lam**2 - 0.04597) + 16.98825 / (lam**2 - 39.43799))
    nz = np.sqrt(4.59423 + 0.06206 / (lam**2 - 0.04763) + 110.80672 / (lam**2 - 86.12171))

    if d == "x":
        return float(nx + dn_dt_ktp_kato(lam, "x") * (T - 20.0))
    if d == "y":
        return float(ny + dn_dt_ktp_kato(lam, "y") * (T - 20.0))
    if d == "z":
        return float(nz + dn_dt_ktp_kato(lam, "z") * (T - 20.0))
    raise ValueError("direction error")

# Pump/idler/signal refractive indices and wave numbers
n_p = n_ktp_kato("z", lambda_p * 1e6, T_C)
n_i = n_ktp_kato("z", lambda_i * 1e6, T_C)
n_s = n_ktp_kato("z", lambda_s * 1e6, T_C)

omega_p = 2 * np.pi * c / lambda_p
omega_i = 2 * np.pi * c / lambda_i
omega_s = 2 * np.pi * c / lambda_s

k_p = 2 * np.pi * n_p / lambda_p
k_i = 2 * np.pi * n_i / lambda_i
k_s = 2 * np.pi * n_s / lambda_s

# MATLAB before-axicon convention: n=1, but k_p_before_axicon = 2*pi*n_p/lambda_p
omega_p_before_axicon = 2 * np.pi * c / lambda_p
k_p_before_axicon = 2 * np.pi * n_p / lambda_p
w0_p_before_axicon = 450e-6

b_p = k_p * w0_p**2
b_i = k_i * w0_i**2
b_s = k_s * w0_s**2
b_p_before_axicon = k_p_before_axicon * w0_p_before_axicon**2

zR_i = np.pi * w0_i**2 * n_i / lambda_i
zR_s = np.pi * w0_s**2 * n_s / lambda_s

theta = abs(np.arcsin((n_biprism / n_p_before_axicon) * np.sin(alpha)) - alpha)

# QPM design from MATLAB
delta_k = k_p + k_i - k_s
Lambda = abs(2 * np.pi / delta_k)
Design = np.array([12.5e-3, 0.5 * Lambda])
Poling_period = delta_k
# MATLAB phase is zeros(length(x), length(z)), so d is effectively identical along x.
d_z = d33 * np.sign(np.cos(2 * np.pi * z / Lambda))
d_z[d_z == 0] = d33

# MATLAB kappa definitions. d(z) is applied explicitly.
kappa_i = 2j * omega_i**2 / (k_i * c**2)
kappa_s = 2j * omega_s**2 / (k_s * c**2)

# Optional depleted pump constants, not MATLAB exact.
kappa_p_dep = 2j * omega_p * d33 / (n_p * c)
kappa_i_dep = 2j * omega_i * d33 / (n_i * c)
kappa_s_dep = 2j * omega_s * d33 / (n_s * c)

# ============================================================
# MATLAB-LIKE HELPER FUNCTIONS
# ============================================================

def I(A: np.ndarray, n: float) -> np.ndarray:
    """MATLAB I = 2*n*eps0*c*abs(A)^2."""
    return 2.0 * n * EPS0 * c * np.abs(A) ** 2


def Power2D(A: np.ndarray, n: float) -> float:
    """MATLAB Power2D = sum(sum(I(A,n)*dx,1)*dy,2)."""
    return float(np.sum(I(A, n)) * dx * dy)


def E0(P_peak: float | np.ndarray, n: float, w0: float) -> float | np.ndarray:
    """MATLAB E0 = sqrt(P/(n*c*eps0*pi*w0^2))."""
    return np.sqrt(np.asarray(P_peak, dtype=float) / (n * c * EPS0 * np.pi * w0**2))


def N_photons_per_sec(A: np.ndarray, n: float, omega: float) -> float:
    """MATLAB N = Power2D(A,n)/(hbar*omega)."""
    return Power2D(A, n) / (HBAR * omega)


def photon_density(A: np.ndarray, n: float, omega: float) -> np.ndarray:
    """The maps MATLAB stores: I(A,n)/(hbar*omega)."""
    return I(A, n) / (HBAR * omega)


def P_participation(rho: np.ndarray) -> float:
    """MATLAB P(I)=int I^2 dA / (int I dA)^2."""
    rho = np.asarray(rho, dtype=float)
    denom = float(np.sum(rho) * dx * dy)
    numer = float(np.sum(rho**2) * dx * dy)
    if denom <= 0.0 or numer <= 0.0:
        return 0.0
    return numer / denom**2


def w_eff_from_rho(rho: np.ndarray) -> float:
    P = P_participation(rho)
    return 0.0 if P <= 0.0 else float(1.0 / np.sqrt(P))


def Ppeak_from_A0(A0: complex, n: float, w0: float) -> float:
    return float(n * EPS0 * c * np.pi * w0**2 * abs(A0) ** 2)

# ============================================================
# PROPAGATION HELPERS
# ============================================================

# Cache Fourier grids and propagation transfer functions.
# This matters a lot because the original script rebuilt exp(i*K2*dz/2k)
# inside the innermost propagation loop.
_K2_GRID_CACHE: dict[tuple[int, int, float, float], np.ndarray] = {}
_PROPAGATOR_CACHE: dict[tuple[int, int, float, float, float, float, float], tuple[np.ndarray, complex]] = {}


def k2_grid(nx: int, ny: int, dx_: float, dy_: float) -> np.ndarray:
    key = (int(nx), int(ny), float(dx_), float(dy_))
    if key not in _K2_GRID_CACHE:
        kx = 2 * np.pi * fftfreq(nx, d=dx_)
        ky = 2 * np.pi * fftfreq(ny, d=dy_)
        KX, KY = np.meshgrid(kx, ky, indexing="xy")
        _K2_GRID_CACHE[key] = KX**2 + KY**2
    return _K2_GRID_CACHE[key]


def get_propagator(nx: int, ny: int, dx_: float, dy_: float, k: float, distance: float):
    key = (int(nx), int(ny), float(dx_), float(dy_), float(k), float(distance), float(PROPAGATION_SIGN))
    if key not in _PROPAGATOR_CACHE:
        K2 = k2_grid(nx, ny, dx_, dy_)
        H = np.exp(1j * PROPAGATION_SIGN * K2 * distance / (2.0 * k))
        carrier = np.exp(1j * k * distance)
        _PROPAGATOR_CACHE[key] = (H.astype(np.complex128, copy=False), carrier)
    return _PROPAGATOR_CACHE[key]


def propagate3_core(A: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray, k: float, distance: float) -> np.ndarray:
    """
    Substitute for missing MATLAB propagate3(A,x,y,k,distance).

    Optimized: the Fourier transfer function is cached by grid/k/distance.
    """
    dx_ = float(x_axis[1] - x_axis[0])
    dy_ = float(y_axis[1] - y_axis[0])
    ny, nx = A.shape
    H, _carrier = get_propagator(nx, ny, dx_, dy_, k, distance)
    return ifft2(fft2(A) * H)


def propagate3_with_carrier(A: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray, k: float, distance: float) -> np.ndarray:
    """Equivalent to MATLAB lines: A=propagate3(...); A=A.*exp(1i*k*distance)."""
    dx_ = float(x_axis[1] - x_axis[0])
    dy_ = float(y_axis[1] - y_axis[0])
    ny, nx = A.shape
    H, carrier = get_propagator(nx, ny, dx_, dy_, k, distance)
    return ifft2(fft2(A) * H) * carrier

# Precompute crystal propagators once for each wavelength.
K2_crystal = k2_grid(Nx, Ny, dx, dy)
H_crystal_i, C_crystal_i = get_propagator(Nx, Ny, dx, dy, k_i, dz)
H_crystal_s, C_crystal_s = get_propagator(Nx, Ny, dx, dy, k_s, dz)
H_crystal_p, C_crystal_p = get_propagator(Nx, Ny, dx, dy, k_p, dz)


def propagate_crystal_with_carrier(A: np.ndarray, k: float, dz_: float) -> np.ndarray:
    # Fast path for the three crystal fields. Falls back to cached generic propagator otherwise.
    if k == k_i and dz_ == dz:
        return ifft2(fft2(A) * H_crystal_i) * C_crystal_i
    if k == k_s and dz_ == dz:
        return ifft2(fft2(A) * H_crystal_s) * C_crystal_s
    if k == k_p and dz_ == dz:
        return ifft2(fft2(A) * H_crystal_p) * C_crystal_p
    H, carrier = get_propagator(A.shape[1], A.shape[0], dx, dy, k, dz_)
    return ifft2(fft2(A) * H) * carrier

# ============================================================
# MATLAB GenerateSpecklesPattern TRANSLATION
# ============================================================

@dataclass
class PumpStruct:
    lambda_: float
    n: float
    omega: float
    k: float
    w0: float
    b: float
    peak_power: complex


@dataclass
class BiprismParameters:
    n: float
    alpha_angle: float
    alpha: float
    theta: float
    thickness: float


def crop_to_crystal_window(E_big: np.ndarray, x_big: np.ndarray, y_big: np.ndarray) -> np.ndarray:
    """Python version of MATLAB left_index:right_index-1 crop to [-0.5mm,0.5mm)."""
    ix = np.where((x_big >= -0.5e-3) & (x_big < 0.5e-3))[0]
    iy = np.where((y_big >= -0.5e-3) & (y_big < 0.5e-3))[0]
    E_crop = E_big[np.ix_(iy, ix)]
    if E_crop.shape != (Ny, Nx):
        raise RuntimeError(f"Bad crop shape {E_crop.shape}; expected {(Ny, Nx)}")
    return E_crop


def make_double_circular_filter_from_fourier_peak(E_fourier: np.ndarray,
                                                  Xb: np.ndarray,
                                                  Yb: np.ndarray,
                                                  radius: float,
                                                  side: str = "x_positive"):
    """
    Make two symmetric circular filters in the Fourier/diffuser plane.

    The first circular window is centered on the strongest intensity point
    inside the chosen half-plane. The second window is centered at the
    inversion-symmetric point through the origin.
    """
    I_fourier = np.abs(E_fourier) ** 2

    side = side.lower()
    if side == "x_positive":
        search_region = Xb > 0
    elif side == "x_negative":
        search_region = Xb < 0
    elif side == "y_positive":
        search_region = Yb > 0
    elif side == "y_negative":
        search_region = Yb < 0
    else:
        raise ValueError("side must be 'x_positive', 'x_negative', 'y_positive', or 'y_negative'")

    I_search = np.where(search_region, I_fourier, -np.inf)
    peak_index = np.unravel_index(np.argmax(I_search), I_search.shape)

    cx1 = float(Xb[peak_index])
    cy1 = float(Yb[peak_index])
    cx2 = -cx1
    cy2 = -cy1

    R1 = np.sqrt((Xb - cx1) ** 2 + (Yb - cy1) ** 2)
    R2 = np.sqrt((Xb - cx2) ** 2 + (Yb - cy2) ** 2)
    mask = ((R1 <= radius) | (R2 <= radius)).astype(float)

    return mask, ((cx1, cy1), (cx2, cy2))


def GenerateSpecklesPattern(pump_struct: PumpStruct,
                            biprism: BiprismParameters,
                            z_tag: float,
                            focusZ: float,
                            f1_: float,
                            f2_: float,
                            dx_: float,
                            dy_: float,
                            rng: np.random.Generator,
                            return_diagnostics: bool = False):
    """Generate the 2D/biprism pump speckle pattern."""
    MaxX_big = 2e-3
    MaxY_big = 2e-3
    x_big = np.arange(-2 * MaxX_big, 2 * MaxX_big, dx_)
    y_big = np.arange(-2 * MaxY_big, 2 * MaxY_big, dy_)
    Xb, Yb = np.meshgrid(x_big, y_big, indexing="xy")

    n_air = 1.0
    k = pump_struct.k
    w0 = pump_struct.w0
    b = pump_struct.b

    x0 = 0.0
    y0 = 0.0

    xi_in = 2 * (z_tag - focusZ) / b
    tau_in = 1.0 / (1.0 + 1j * xi_in)

    E_transverse = (
        pump_struct.peak_power * tau_in
        * np.exp(-(((Xb - x0) ** 2 + (Yb - y0) ** 2) / w0**2) * tau_in)
        * np.exp(1j * k * (z_tag - focusZ))
    )

    # 2D/biprism phase: replace radial axicon phase by a 1D wedge phase.
    # For BIPRISM_AXIS="x", the phase is proportional to |x| and invariant along y.
    axis = BIPRISM_AXIS.lower()
    if axis == "x":
        coord = np.abs(Xb)
    elif axis == "y":
        coord = np.abs(Yb)
    else:
        raise ValueError("BIPRISM_AXIS must be 'x' or 'y'")

    phi_biprism_1 = k * (biprism.n - n_air) * np.tan(biprism.alpha) * coord
    E_after_biprism = E_transverse * np.exp(1j * phi_biprism_1)

    E_propagate_d = propagate3_with_carrier(E_after_biprism, x_big, y_big, k, AXICON_FREE_PROP_DISTANCE)

    E_before_f1_lens = propagate3_with_carrier(E_propagate_d, x_big, y_big, k, f1_)
    E_after_f1_lens = E_before_f1_lens * np.exp(-1j * k * (Xb**2 + Yb**2) / (2 * f1_))

    # Fourier plane / diffuser plane.
    E_propagate_f1 = propagate3_with_carrier(E_after_f1_lens, x_big, y_big, k, f1_)

    ny_big, nx_big = E_propagate_f1.shape
    phi_rand = 2 * np.pi * rng.random((ny_big, nx_big)) - np.pi
    amp_rand = rng.standard_normal((ny_big, nx_big))

    # Amplitude + phase diffuser, as in the 2D biprism version.
    E_after_diffuser = E_propagate_f1 * np.exp(1j * phi_rand)

    # Double circular Fourier-plane filter immediately after diffuser.
    # Centers are determined from the peak intensity in the Fourier plane before diffuser.
    # The second aperture is the inversion-symmetric partner through the origin.
    if USE_DOUBLE_CIRCULAR_FILTER:
        double_filter_mask, double_filter_centers = make_double_circular_filter_from_fourier_peak(
            E_fourier=E_propagate_f1,
            Xb=Xb,
            Yb=Yb,
            radius=DOUBLE_FILTER_RADIUS,
            side=DOUBLE_FILTER_PEAK_SIDE,
        )
        E_after_double_filter = E_after_diffuser * double_filter_mask
    else:
        double_filter_mask = np.ones_like(E_after_diffuser, dtype=float)
        double_filter_centers = ((np.nan, np.nan), (np.nan, np.nan))
        E_after_double_filter = E_after_diffuser

    E_propagate_f2_before_lens = propagate3_with_carrier(E_after_double_filter, x_big, y_big, k, f2_)
    E_after_f2_lens = E_propagate_f2_before_lens * np.exp(-1j * k * (Xb**2 + Yb**2) / (2 * f2_))
    E_propagate_f2_after_lens = propagate3_with_carrier(E_after_f2_lens, x_big, y_big, k, f2_)

    E_speckles = crop_to_crystal_window(E_propagate_f2_after_lens, x_big, y_big)

    if not return_diagnostics:
        return E_speckles

    diagnostics = {
        "x_big": x_big,
        "y_big": y_big,
        "generated_before_biprism": E_transverse,
        "after_biprism": E_after_biprism,
        "after_60mm": E_propagate_d,
        "before_f1_lens": E_before_f1_lens,
        "after_f1_lens": E_after_f1_lens,
        "fourier_plane_before_diffuser": E_propagate_f1,
        "after_diffuser": E_after_diffuser,
        "double_filter_mask": double_filter_mask,
        "after_double_filter": E_after_double_filter,
        "before_f2_lens": E_propagate_f2_before_lens,
        "after_f2_lens": E_after_f2_lens,
        "crystal_entrance_big": E_propagate_f2_after_lens,
        "crystal_entrance_crop": E_speckles,
        "phi_rand": phi_rand,
        "amp_rand": amp_rand,
        "double_filter_centers": double_filter_centers,
    }
    return E_speckles, diagnostics

# ============================================================
# INITIAL CONDITIONS
# ============================================================

def gaussian_field_matlab(A0: complex,
                          k: float,
                          w0: float,
                          b: float,
                          z_tag: float,
                          focusZ: float,
                          theta_incident: float = 0.0,
                          offset_x: float = 0.0,
                          offset_y: float = 0.0) -> np.ndarray:
    xi = 2 * (z_tag - focusZ) / b
    tau = 1.0 / (1.0 + 1j * xi)
    return (
        A0 * tau
        * np.exp(-(((X - offset_x) ** 2 + (Y - offset_y) ** 2) / w0**2) * tau)
        * np.exp(1j * k * (np.sin(theta_incident) * (X - offset_x) + np.cos(theta_incident) * (z_tag - focusZ)))
    ).astype(np.complex128)


def initialize_fields_for_realization(realization_index_zero_based: int,
                                      peak_power: float,
                                      rng: np.random.Generator,
                                      alpha_angle_current: float,
                                      return_pump_diagnostics: bool = False):
    """MATLAB initialization inside if n == 1.

    alpha_angle_current is the biprism angle for the current sweep point.
    The ordered/no-disorder realization is independent of this angle, but we
    still pass it through so every angle case is handled by the same call path.
    """
    z_tag = z[0]
    alpha_current = float(alpha_angle_current) * np.pi / 180.0
    theta_current = abs(np.arcsin((n_biprism / n_p_before_axicon) * np.sin(alpha_current)) - alpha_current)

    # Pump
    if realization_index_zero_based == 0:
        E_p = gaussian_field_matlab(
            E0(peak_power, n_p, w0_p), k_p, w0_p, b_p, z_tag, FocusZ,
            theta_incident=0.0, offset_x=0.0, offset_y=0.0
        )
        pump_diag = {"crystal_entrance_crop": E_p}
    else:
        pump_struct_before_axicon = PumpStruct(
            lambda_=lambda_p,
            n=n_p_before_axicon,
            omega=omega_p_before_axicon,
            k=k_p_before_axicon,
            w0=w0_p_before_axicon,
            b=b_p_before_axicon,
            # MATLAB uses E0(peak_power_vec(i), n_p, w0_p) even before biprism.
            peak_power=E0(peak_power, n_p, w0_p),
        )
        biprism_parameters = BiprismParameters(
            n=n_biprism,
            alpha_angle=float(alpha_angle_current),
            alpha=alpha_current,
            theta=theta_current,
            thickness=thickness,
        )
        if return_pump_diagnostics:
            E_p, pump_diag = GenerateSpecklesPattern(
                pump_struct_before_axicon, biprism_parameters,
                z_tag, FocusZ, f1, f2, dx, dy, rng, return_diagnostics=True
            )
        else:
            E_p = GenerateSpecklesPattern(
                pump_struct_before_axicon, biprism_parameters,
                z_tag, FocusZ, f1, f2, dx, dy, rng, return_diagnostics=False
            )
            pump_diag = {"crystal_entrance_crop": E_p}

    # Idler/signal
    theta_incident_idler = 0.0
    theta_incident_signal = 0.0

    E_i = np.zeros((Ny, Nx), dtype=np.complex128)
    E_s = np.zeros_like(E_i)

    if FREQ == 1:
        E_i = gaussian_field_matlab(E0(0.01, n_i, w0_i), k_i, w0_i, b_i, z_tag, FocusZ, theta_incident_idler)
    elif FREQ == 2:
        E_s = gaussian_field_matlab(E0(0.01, n_s, w0_s), k_s, w0_s, b_s, z_tag, FocusZ, theta_incident_signal)
    else:
        E_i = (1.0 / np.sqrt(2.0)) * gaussian_field_matlab(E0(0.01, n_i, w0_i), k_i, w0_i, b_i, z_tag, FocusZ, theta_incident_idler)
        if SIGNAL_INIT_ZERO:
            E_s = np.zeros_like(E_i)
        else:
            E_s = (1.0 / np.sqrt(2.0)) * gaussian_field_matlab(E0(0.01, n_s, w0_s), k_s, w0_s, b_s, z_tag, FocusZ, theta_incident_signal)

    return E_p.astype(np.complex128), E_i.astype(np.complex128), E_s.astype(np.complex128), pump_diag

# ============================================================
# NONLINEAR UPDATE
# ============================================================

def nonlinear_rhs_matlab_undepleted(E_p: np.ndarray, E_i: np.ndarray, E_s: np.ndarray, d_now: float):
    dEi_dz = kappa_i * d_now * np.conj(E_p) * E_s
    dEs_dz = kappa_s * np.conj(d_now) * E_p * E_i
    return dEi_dz, dEs_dz


def nonlinear_euler_matlab(E_p: np.ndarray, E_i: np.ndarray, E_s: np.ndarray, d_now: float):
    dEi_dz, dEs_dz = nonlinear_rhs_matlab_undepleted(E_p, E_i, E_s, d_now)
    E_i_new = E_i + dEi_dz * dz
    E_s_new = E_s + dEs_dz * dz
    return E_p, E_i_new, E_s_new


def nonlinear_rk4_undepleted(E_p: np.ndarray, E_i: np.ndarray, E_s: np.ndarray, d_now: float):
    k1i, k1s = nonlinear_rhs_matlab_undepleted(E_p, E_i, E_s, d_now)
    k2i, k2s = nonlinear_rhs_matlab_undepleted(E_p, E_i + 0.5 * dz * k1i, E_s + 0.5 * dz * k1s, d_now)
    k3i, k3s = nonlinear_rhs_matlab_undepleted(E_p, E_i + 0.5 * dz * k2i, E_s + 0.5 * dz * k2s, d_now)
    k4i, k4s = nonlinear_rhs_matlab_undepleted(E_p, E_i + dz * k3i, E_s + dz * k3s, d_now)
    E_i_new = E_i + (dz / 6.0) * (k1i + 2 * k2i + 2 * k3i + k4i)
    E_s_new = E_s + (dz / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s)
    return E_p, E_i_new, E_s_new


def nonlinear_rk4_depleted_not_matlab(E_p: np.ndarray, E_i: np.ndarray, E_s: np.ndarray):
    def F(P_, I_, S_):
        # This is not MATLAB exact. Use only when intentionally relaxing assumptions.
        dP = kappa_p_dep * S_ * np.conj(I_)
        dI = kappa_i_dep * S_ * np.conj(P_)
        dS = kappa_s_dep * P_ * I_
        return dP, dI, dS

    k1p, k1i, k1s = F(E_p, E_i, E_s)
    k2p, k2i, k2s = F(E_p + 0.5 * dz * k1p, E_i + 0.5 * dz * k1i, E_s + 0.5 * dz * k1s)
    k3p, k3i, k3s = F(E_p + 0.5 * dz * k2p, E_i + 0.5 * dz * k2i, E_s + 0.5 * dz * k2s)
    k4p, k4i, k4s = F(E_p + dz * k3p, E_i + dz * k3i, E_s + dz * k3s)

    E_p_new = E_p + (dz / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
    E_i_new = E_i + (dz / 6.0) * (k1i + 2 * k2i + 2 * k3i + k4i)
    E_s_new = E_s + (dz / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s)
    return E_p_new, E_i_new, E_s_new


def nonlinear_step(E_p: np.ndarray, E_i: np.ndarray, E_s: np.ndarray, d_now: float):
    if USE_PUMP_DEPLETION:
        return nonlinear_rk4_depleted_not_matlab(E_p, E_i, E_s)
    if USE_RK4_UNDEPLETED_NONLINEAR:
        return nonlinear_rk4_undepleted(E_p, E_i, E_s, d_now)
    return nonlinear_euler_matlab(E_p, E_i, E_s, d_now)

# ============================================================
# DIAGNOSTIC PLOTTING HELPERS
# ============================================================

def savefig(fig, filename: str):
    if SAVE_FIGURES:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / filename
        fig.savefig(path, dpi=160, bbox_inches="tight")
        print(f"  saved figure: {path}")


def field_extent_for_diag(A: np.ndarray, diag: dict | None = None):
    if A.shape == (Ny, Nx):
        return extent_mm
    if diag is not None and "x_big" in diag and "y_big" in diag:
        xb = diag["x_big"]
        yb = diag["y_big"]
        return [xb[0] * 1e3, xb[-1] * 1e3, yb[0] * 1e3, yb[-1] * 1e3]
    return None


def plot_pump_generation_diagnostics(diag: dict, n_for_intensity: float, title: str, filename: str):
    keys = [
        "generated_before_biprism",
        "after_biprism",
        "after_60mm",
        "before_f1_lens",
        "after_f1_lens",
        "fourier_plane_before_diffuser",
        "after_diffuser",
        "double_filter_mask",
        "after_double_filter",
        "before_f2_lens",
        "after_f2_lens",
        "crystal_entrance_big",
        "crystal_entrance_crop",
    ]
    keys = [k for k in keys if k in diag]
    ncols = 3
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.1 * ncols, 4.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    fig.suptitle(title, fontsize=13)

    for ax, key in zip(axes, keys):
        A = diag[key]
        if key == "double_filter_mask":
            Imap = A
        else:
            Imap = I(A, n_for_intensity)
        ext = field_extent_for_diag(A, diag)
        im = ax.imshow(Imap, origin="lower", extent=ext, aspect="equal")
        ax.set_title(key.replace("_", " "), fontsize=9)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="I [W/m²]")

    for ax in axes[len(keys):]:
        ax.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, filename)


def plot_along_crystal_snapshots(rho_snaps: np.ndarray, z_snaps: np.ndarray, title: str, filename: str):
    if rho_snaps is None or rho_snaps.size == 0:
        return
    n_snap = rho_snaps.shape[0]
    ncols = 4
    nrows = int(np.ceil(n_snap / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.7 * nrows))
    axes = np.atleast_1d(axes).ravel()
    vmax = np.max(rho_snaps)
    fig.suptitle(title, fontsize=13)

    for j in range(n_snap):
        ax = axes[j]
        im = ax.imshow(rho_snaps[j], origin="lower", extent=extent_mm, aspect="equal", vmin=0, vmax=vmax)
        ax.set_title(f"z = {z_snaps[j]*1e3:.2f} mm", fontsize=9)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes[n_snap:]:
        ax.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, filename)


def plot_output_maps(ordered: dict, disordered: dict, power_label: str, filename: str):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    fig.suptitle(f"Output photon-flux-density maps | {power_label}", fontsize=13)
    panels = [
        (ordered["Ii_output"], "ordered idler"),
        (ordered["Is_output"], "ordered signal"),
        (ordered["Itot_output"], "ordered total"),
        (ordered["Ip_output"], "ordered pump"),
        (disordered["Ii_output"], "disordered idler avg"),
        (disordered["Is_output"], "disordered signal avg"),
        (disordered["Itot_output"], "disordered total avg"),
        (disordered["Ip_output"], "disordered pump last"),
    ]
    for ax, (arr, ttl) in zip(axes.ravel(), panels):
        im = ax.imshow(arr, origin="lower", extent=extent_mm, aspect="equal")
        ax.set_title(ttl)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, filename)


def plot_photon_numbers(z_: np.ndarray, ordered: dict, disordered: dict, power_label: str, filename: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z_ * 1e3, ordered["Ni_along_z"], label="ordered Ni")
    ax.plot(z_ * 1e3, ordered["Ns_along_z"], label="ordered Ns")
    ax.plot(z_ * 1e3, disordered["Ni_along_z"], "--", label="disordered Ni avg")
    ax.plot(z_ * 1e3, disordered["Ns_along_z"], "--", label="disordered Ns avg")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("photon flux rate [photons/s]")
    ax.set_title(f"Photon flux along z | {power_label}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    savefig(fig, filename)


def plot_weff(z_frames: np.ndarray, ordered: dict, disordered: dict, power_label: str, filename: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z_frames * 1e3, ordered["w_eff_total_along_z"] * 1e6, label="ordered total")
    ax.plot(z_frames * 1e3, disordered["w_eff_total_along_z"] * 1e6, label="disordered total avg-P")
    ax.plot(z_frames * 1e3, ordered["w_eff_signal_along_z"] * 1e6, label="ordered signal", alpha=0.75)
    ax.plot(z_frames * 1e3, ordered["w_eff_idler_along_z"] * 1e6, label="ordered idler", alpha=0.75)
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("w_eff [µm], MATLAB definition 1/sqrt(P)")
    ax.set_title(f"Effective width along z | {power_label}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    savefig(fig, filename)


def plot_log_profiles(ordered: dict, disordered: dict, power_label: str, filename: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, axis_name in zip(axes, ["x", "y"]):
        if axis_name == "x":
            pos = x
            ord_prof = np.sum(ordered["Itot_output"], axis=0) * dy
            dis_prof = np.sum(disordered["Itot_output"], axis=0) * dy
            xlabel = "x [mm]"
        else:
            pos = y
            ord_prof = np.sum(ordered["Itot_output"], axis=1) * dx
            dis_prof = np.sum(disordered["Itot_output"], axis=1) * dx
            xlabel = "y [mm]"
        eps = 1e-30
        ord_prof = ord_prof / (np.max(ord_prof) + eps)
        dis_prof = dis_prof / (np.max(dis_prof) + eps)
        ax.plot(pos * 1e3, np.log(np.maximum(ord_prof, eps)), label="ordered total")
        ax.plot(pos * 1e3, np.log(np.maximum(dis_prof, eps)), label="disordered total avg")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ln(normalized profile)")
        ax.set_title(f"log profile vs {axis_name}")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(f"Output log profiles | {power_label}")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    savefig(fig, filename)

# ============================================================
# MAIN SIMULATION FOR ONE REALIZATION
# ============================================================

def frame_indices() -> np.ndarray:
    # MATLAB stores n==1 and mod(n,frame_ratio)==0 with index 1+round(n/frame_ratio).
    # In zero-based Python, include 0 and every FRAME_RATIO-1, 2*FRAME_RATIO-1, ...
    idx = np.unique(np.r_[0, np.arange(FRAME_RATIO - 1, Nz, FRAME_RATIO)])
    return idx.astype(int)


def snapshot_indices() -> np.ndarray:
    return np.unique(np.round(np.linspace(0, Nz - 1, N_SNAPSHOTS_ALONG_CRYSTAL)).astype(int))


def run_one_realization(realization_index_zero_based: int,
                        peak_power: float,
                        rng: np.random.Generator,
                        alpha_angle_current: float,
                        want_pump_diagnostics: bool = False):
    matlab_realization_number = realization_index_zero_based + 1
    E_p, E_i, E_s, pump_diag = initialize_fields_for_realization(
        realization_index_zero_based, peak_power, rng,
        alpha_angle_current=alpha_angle_current,
        return_pump_diagnostics=want_pump_diagnostics
    )

    fidx = frame_indices()
    sidx = snapshot_indices()
    fslot = {int(idx): j for j, idx in enumerate(fidx)}
    sslot = {int(idx): j for j, idx in enumerate(sidx)}
    z_frames = z[fidx]
    z_snaps = z[sidx]

    n_frames = len(fidx)
    if STORE_COMPLEX_FRAMES:
        Ei_along_z = np.zeros((n_frames, Ny, Nx), dtype=np.complex128)
        Es_along_z = np.zeros_like(Ei_along_z)
        Ep_along_z = np.zeros_like(Ei_along_z)
    else:
        Ei_along_z = Es_along_z = Ep_along_z = None

    Ii_along_z = np.zeros((n_frames, Ny, Nx), dtype=float)
    Is_along_z = np.zeros_like(Ii_along_z)
    Ip_along_z = np.zeros_like(Ii_along_z)
    Itot_along_z = np.zeros_like(Ii_along_z)

    Ni_along_z = np.zeros(Nz)
    Ns_along_z = np.zeros(Nz)

    pump_snaps = np.zeros((len(sidx), Ny, Nx), dtype=float)
    idler_snaps = np.zeros_like(pump_snaps)
    signal_snaps = np.zeros_like(pump_snaps)

    print(f"    start propagation: realization {matlab_realization_number}, Nz={Nz}")
    t0 = time.time()

    for n in range(Nz):
        # MATLAB loop: for n=1:length(z), z_tag=z(n). Fields initialized before nonlinear update.
        d_now = d_z[n]

        # Nonlinear equations, MATLAB order.
        E_p, E_i, E_s = nonlinear_step(E_p, E_i, E_s, d_now)

        # Propagate all fields, MATLAB order and carrier multiplication.
        E_i = propagate_crystal_with_carrier(E_i, k_i, dz)
        E_s = propagate_crystal_with_carrier(E_s, k_s, dz)
        E_p = propagate_crystal_with_carrier(E_p, k_p, dz)

        Ni_along_z[n] = N_photons_per_sec(E_i, n_i, omega_i)
        Ns_along_z[n] = N_photons_per_sec(E_s, n_s, omega_s)

        if n in fslot:
            j = fslot[n]
            if STORE_COMPLEX_FRAMES:
                Ei_along_z[j] = E_i
                Es_along_z[j] = E_s
                Ep_along_z[j] = E_p
            Ii_along_z[j] = photon_density(E_i, n_i, omega_i)
            Is_along_z[j] = photon_density(E_s, n_s, omega_s)
            Ip_along_z[j] = photon_density(E_p, n_p, omega_p)
            Itot_along_z[j] = Ii_along_z[j] + Is_along_z[j]

        if n in sslot:
            j = sslot[n]
            pump_snaps[j] = photon_density(E_p, n_p, omega_p)
            idler_snaps[j] = photon_density(E_i, n_i, omega_i)
            signal_snaps[j] = photon_density(E_s, n_s, omega_s)

        # MATLAB-like progress: quarters
        if (n + 1) % round(Nz / 4) == 0:
            pct = 100 * (n + 1) / Nz
            elapsed = time.time() - t0
            print(f"      {pct:.0f}% for realization {matlab_realization_number} done | elapsed {elapsed:.1f} s")

    Ii_output = photon_density(E_i, n_i, omega_i)
    Is_output = photon_density(E_s, n_s, omega_s)
    Ip_output = photon_density(E_p, n_p, omega_p)
    Itot_output = Ii_output + Is_output

    # w_eff along stored frames
    w_eff_total_along_z = np.array([w_eff_from_rho(Itot_along_z[j]) for j in range(n_frames)])
    w_eff_signal_along_z = np.array([w_eff_from_rho(Is_along_z[j]) for j in range(n_frames)])
    w_eff_idler_along_z = np.array([w_eff_from_rho(Ii_along_z[j]) for j in range(n_frames)])

    return {
        "E_p": E_p,
        "E_i": E_i,
        "E_s": E_s,
        "pump_diag": pump_diag,
        "Ei_along_z": Ei_along_z,
        "Es_along_z": Es_along_z,
        "Ep_along_z": Ep_along_z,
        "Ii_along_z": Ii_along_z,
        "Is_along_z": Is_along_z,
        "Ip_along_z": Ip_along_z,
        "Itot_along_z": Itot_along_z,
        "Ii_output": Ii_output,
        "Is_output": Is_output,
        "Ip_output": Ip_output,
        "Itot_output": Itot_output,
        "Ni_along_z": Ni_along_z,
        "Ns_along_z": Ns_along_z,
        "z_frames": z_frames,
        "z_snaps": z_snaps,
        "pump_snaps": pump_snaps,
        "idler_snaps": idler_snaps,
        "signal_snaps": signal_snaps,
        "P_output_total": P_participation(Itot_output),
        "P_output_signal": P_participation(Is_output),
        "P_output_idler": P_participation(Ii_output),
        "w_eff_output_total": w_eff_from_rho(Itot_output),
        "w_eff_output_signal": w_eff_from_rho(Is_output),
        "w_eff_output_idler": w_eff_from_rho(Ii_output),
        "w_eff_total_along_z": w_eff_total_along_z,
        "w_eff_signal_along_z": w_eff_signal_along_z,
        "w_eff_idler_along_z": w_eff_idler_along_z,
    }


# ============================================================
# COMBINED "SAME GRAPHS WE'VE BEEN USING" PLOTTING
# ============================================================

def _stack_for_field(results: list[dict], field_key: str, use_ordered_first: bool = True):
    """
    Build a stack of z=L maps for side-by-side comparison.

    First panel: ordered/no-disorder result from the first pump power.
    Remaining panels: disordered ensemble-averaged result for each pump power.
    """
    maps = []
    labels = []

    if use_ordered_first:
        maps.append(results[0]["ordered"][field_key])
        labels.append("ordered / no disorder")

    for r in results:
        maps.append(r["disordered"][field_key])
        labels.append(f"alpha={r['alpha_angle_deg']:.1f}° disordered")

    return np.asarray(maps), labels


def _profile_from_map(arr: np.ndarray, axis_name: str):
    if axis_name == "x":
        return x, np.sum(arr, axis=0) * dy, "x [mm]", "summed over y"
    if axis_name == "y":
        return y, np.sum(arr, axis=1) * dx, "y [mm]", "summed over x"
    raise ValueError("axis_name must be 'x' or 'y'")


def _safe_log_normalized(prof: np.ndarray, eps: float = 1e-30):
    prof = np.asarray(prof, dtype=float)
    prof = prof / (np.max(prof) + eps)
    return np.log(np.maximum(prof, eps))


def _crop_slices_from_stack(stack: np.ndarray, rel_level: float = 1e-3, pad_pix: int = 15):
    arr = np.asarray(stack)
    if arr.ndim == 2:
        arr = arr[None, :, :]

    vmax = np.max(arr)
    if vmax <= 0:
        return slice(0, arr.shape[-2]), slice(0, arr.shape[-1])

    mask = arr >= rel_level * vmax
    if not np.any(mask):
        return slice(0, arr.shape[-2]), slice(0, arr.shape[-1])

    y_any = np.any(mask, axis=(0, 2))
    x_any = np.any(mask, axis=(0, 1))

    yi = np.where(y_any)[0]
    xi = np.where(x_any)[0]

    y0 = max(0, yi[0] - pad_pix)
    y1 = min(arr.shape[-2], yi[-1] + pad_pix + 1)
    x0 = max(0, xi[0] - pad_pix)
    x1 = min(arr.shape[-1], xi[-1] + pad_pix + 1)

    return slice(y0, y1), slice(x0, x1)


def _extent_from_slices(sy: slice, sx: slice):
    return [
        x[sx.start] * 1e3,
        x[sx.stop - 1] * 1e3,
        y[sy.start] * 1e3,
        y[sy.stop - 1] * 1e3,
    ]


def plot_combined_heatmaps(results: list[dict]):
    """
    Side-by-side z=L heatmaps.

    For each field:
        first panel = ordered/no-disorder case from the first pump power
        next panels = disordered ensemble averages for all pump powers
    """
    field_map = {
        "idler": "Ii_output",
        "signal": "Is_output",
        "total": "Itot_output",
    }

    for field_name, key in field_map.items():
        stack, labels = _stack_for_field(results, key, use_ordered_first=True)
        sy, sx = _crop_slices_from_stack(stack, rel_level=1e-3, pad_pix=15)
        ext = _extent_from_slices(sy, sx)

        ncols = stack.shape[0]
        fig, axes = plt.subplots(1, ncols, figsize=(4.4 * ncols, 4.3), squeeze=False)
        axes = axes.ravel()
        fig.suptitle(
            f"{field_name}: z=L maps | first = ordered/no disorder, then disordered biprism angles",
            fontsize=13,
        )

        for j, ax in enumerate(axes):
            panel = stack[j, sy, sx]
            vmax = np.max(panel)
            if vmax <= 0:
                vmax = 1.0
            im = ax.imshow(panel, origin="lower", extent=ext, aspect="equal", vmin=0, vmax=vmax)
            ax.set_title(f"{labels[j]}\nmax={np.max(panel):.2e}", fontsize=9)
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
            if np.max(panel) <= 0:
                ax.text(0.5, 0.5, "identically zero", transform=ax.transAxes,
                        ha="center", va="center", fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.tight_layout(rect=[0, 0, 1, 0.90])
        savefig(fig, f"COMBINED_{field_name}_zL_heatmaps_ordered_then_angles.png")


def plot_combined_weff_vs_z(results: list[dict]):
    """
    w_eff(z) on one graph for all pump powers, separately for idler/signal/total.
    Uses the MATLAB/paper definition already stored in the results.
    """
    fields = {
        "idler": "w_eff_idler_along_z",
        "signal": "w_eff_signal_along_z",
        "total": "w_eff_total_along_z",
    }

    for field_name, key in fields.items():
        fig, ax = plt.subplots(figsize=(8.5, 5.2))

        # Ordered reference from first power
        z_frames = results[0]["ordered"]["z_frames"]
        ax.plot(
            z_frames * 1e3,
            results[0]["ordered"][key] * 1e6,
            "k--",
            linewidth=2.0,
            label="ordered / no disorder",
        )

        for r in results:
            z_frames = r["disordered"]["z_frames"]
            ax.plot(
                z_frames * 1e3,
                r["disordered"][key] * 1e6,
                label=f"alpha={r['alpha_angle_deg']:.1f}° disordered",
            )

        ax.set_xlabel("z [mm]")
        ax.set_ylabel(r"$w_{\rm eff}=1/\sqrt{P}$ [µm]")
        ax.set_title(f"{field_name}: w_eff(z), MATLAB definition")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        savefig(fig, f"COMBINED_{field_name}_weff_vs_z_all_angles.png")


def plot_combined_log_profiles(results: list[dict]):
    """
    z=L log profiles for all angles on the same graph.
    Separate plots are produced for x/y and for idler/signal/total.
    """
    field_map = {
        "idler": "Ii_output",
        "signal": "Is_output",
        "total": "Itot_output",
    }

    for field_name, key in field_map.items():
        stack, labels = _stack_for_field(results, key, use_ordered_first=True)

        for axis_name in ["x", "y"]:
            fig, ax = plt.subplots(figsize=(8.5, 5.2))

            for j in range(stack.shape[0]):
                pos, prof, xlabel, sum_label = _profile_from_map(stack[j], axis_name)
                ax.plot(pos * 1e3, _safe_log_normalized(prof), label=labels[j])

            ax.set_xlabel(xlabel)
            ax.set_ylabel("ln(normalized profile)")
            ax.set_title(f"{field_name}: z=L log profile vs {axis_name}, {sum_label}")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            savefig(fig, f"COMBINED_{field_name}_log_profile_zL_vs_{axis_name}_all_angles.png")


def plot_combined_pump_along_crystal(results: list[dict]):
    """
    Pump snapshots along the crystal.

    This keeps the same idea as the newer scripts:
    rows = ordered reference + disordered biprism angles
    columns = z snapshots.
    """
    rows = []
    row_labels = []

    rows.append(results[0]["ordered"]["pump_snaps"])
    row_labels.append("ordered / no disorder")

    for r in results:
        rows.append(r["disordered"]["pump_snaps"])
        row_labels.append(f"alpha={r['alpha_angle_deg']:.1f}° disordered")

    nrows = len(rows)
    ncols = rows[0].shape[0]
    z_snaps = results[0]["ordered"]["z_snaps"]

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.8 * nrows), squeeze=False)
    fig.suptitle("Pump along crystal | rows = ordered/disordered biprism angles", fontsize=13)

    for rr in range(nrows):
        vmax = np.max(rows[rr])
        if vmax <= 0:
            vmax = 1.0

        for cc in range(ncols):
            ax = axes[rr, cc]
            im = ax.imshow(rows[rr][cc], origin="lower", extent=extent_mm, aspect="equal", vmin=0, vmax=vmax)
            if rr == 0:
                ax.set_title(f"z={z_snaps[cc]*1e3:.2f} mm", fontsize=8)
            if cc == 0:
                ax.set_ylabel(row_labels[rr], fontsize=8)
            else:
                ax.set_yticks([])
            ax.set_xticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, "COMBINED_pump_along_crystal_ordered_then_angles.png")


def make_combined_graphs_like_current_scripts(results: list[dict]):
    print("\nMaking combined comparison graphs...")
    plot_combined_heatmaps(results)
    plot_combined_weff_vs_z(results)
    plot_combined_log_profiles(results)
    plot_combined_pump_along_crystal(results)

# ============================================================
# MAIN DRIVER
# ============================================================


# ============================================================
# PARALLELIZATION / STREAMING AVERAGE HELPERS
# ============================================================

def run_disordered_worker(args):
    """
    Top-level worker for Windows multiprocessing.

    Each worker computes exactly one disordered realization and returns its
    result dictionary. Keep this function top-level so it is picklable under
    the Windows spawn start method.
    """
    iang, alpha_angle_current, peak_power, realization = args
    rng = np.random.default_rng(RNG_SEED_BASE + 100000 * iang + realization)
    return realization, run_one_realization(
        realization,
        peak_power,
        rng,
        alpha_angle_current=alpha_angle_current,
        want_pump_diagnostics=False,
    )


def make_disordered_accumulator() -> dict:
    return {
        "count": 0,
        "map_sums": {},
        "along_sums": {},
        "Ni_sum": None,
        "Ns_sum": None,
        "P_output_total_sum": 0.0,
        "P_output_signal_sum": 0.0,
        "P_output_idler_sum": 0.0,
        "P_total_along_sum": None,
        "P_signal_along_sum": None,
        "P_idler_along_sum": None,
        "z_frames": None,
        "z_snaps": None,
        "last_pump_snaps": None,
        "last_idler_snaps": None,
        "last_signal_snaps": None,
    }


def accumulate_disordered_result(acc: dict, r: dict) -> None:
    """
    Add one disordered realization into a streaming accumulator.

    This replaces the RAM-heavy pattern of storing all N_REALIZATION result
    dictionaries and only averaging at the end.
    """
    acc["count"] += 1

    for key in ["Ii_output", "Is_output", "Ip_output", "Itot_output"]:
        if key not in acc["map_sums"]:
            acc["map_sums"][key] = np.zeros_like(r[key], dtype=float)
        acc["map_sums"][key] += r[key]

    for key in ["Ii_along_z", "Is_along_z", "Ip_along_z", "Itot_along_z"]:
        if key not in acc["along_sums"]:
            acc["along_sums"][key] = np.zeros_like(r[key], dtype=float)
        acc["along_sums"][key] += r[key]

    if acc["Ni_sum"] is None:
        acc["Ni_sum"] = np.zeros_like(r["Ni_along_z"], dtype=float)
        acc["Ns_sum"] = np.zeros_like(r["Ns_along_z"], dtype=float)
    acc["Ni_sum"] += r["Ni_along_z"]
    acc["Ns_sum"] += r["Ns_along_z"]

    acc["P_output_total_sum"] += r["P_output_total"]
    acc["P_output_signal_sum"] += r["P_output_signal"]
    acc["P_output_idler_sum"] += r["P_output_idler"]

    n_frames = r["Itot_along_z"].shape[0]
    if acc["P_total_along_sum"] is None:
        acc["P_total_along_sum"] = np.zeros(n_frames, dtype=float)
        acc["P_signal_along_sum"] = np.zeros(n_frames, dtype=float)
        acc["P_idler_along_sum"] = np.zeros(n_frames, dtype=float)

    acc["P_total_along_sum"] += np.array([P_participation(r["Itot_along_z"][j]) for j in range(n_frames)])
    acc["P_signal_along_sum"] += np.array([P_participation(r["Is_along_z"][j]) for j in range(n_frames)])
    acc["P_idler_along_sum"] += np.array([P_participation(r["Ii_along_z"][j]) for j in range(n_frames)])

    acc["z_frames"] = r["z_frames"]
    acc["z_snaps"] = r["z_snaps"]
    acc["last_pump_snaps"] = r["pump_snaps"]
    acc["last_idler_snaps"] = r["idler_snaps"]
    acc["last_signal_snaps"] = r["signal_snaps"]


def finalize_disordered_accumulator(acc: dict) -> dict:
    n_dis = acc["count"]
    if n_dis <= 0:
        raise ValueError("No disordered realizations accumulated")

    avg = {}

    for key, arr_sum in acc["map_sums"].items():
        avg[key] = arr_sum / n_dis

    for key, arr_sum in acc["along_sums"].items():
        avg[key] = arr_sum / n_dis

    avg["Ni_along_z"] = acc["Ni_sum"] / n_dis
    avg["Ns_along_z"] = acc["Ns_sum"] / n_dis

    P_total_avg = acc["P_output_total_sum"] / n_dis
    P_signal_avg = acc["P_output_signal_sum"] / n_dis
    P_idler_avg = acc["P_output_idler_sum"] / n_dis

    avg["P_output_total"] = P_total_avg
    avg["P_output_signal"] = P_signal_avg
    avg["P_output_idler"] = P_idler_avg
    avg["w_eff_output_total"] = 0.0 if P_total_avg <= 0 else 1.0 / np.sqrt(P_total_avg)
    avg["w_eff_output_signal"] = 0.0 if P_signal_avg <= 0 else 1.0 / np.sqrt(P_signal_avg)
    avg["w_eff_output_idler"] = 0.0 if P_idler_avg <= 0 else 1.0 / np.sqrt(P_idler_avg)

    P_total_along = acc["P_total_along_sum"] / n_dis
    P_signal_along = acc["P_signal_along_sum"] / n_dis
    P_idler_along = acc["P_idler_along_sum"] / n_dis

    avg["w_eff_total_along_z"] = np.array([0.0 if P <= 0 else 1.0 / np.sqrt(P) for P in P_total_along])
    avg["w_eff_signal_along_z"] = np.array([0.0 if P <= 0 else 1.0 / np.sqrt(P) for P in P_signal_along])
    avg["w_eff_idler_along_z"] = np.array([0.0 if P <= 0 else 1.0 / np.sqrt(P) for P in P_idler_along])

    avg["z_frames"] = acc["z_frames"]
    avg["pump_snaps"] = acc["last_pump_snaps"]
    avg["idler_snaps"] = acc["last_idler_snaps"]
    avg["signal_snaps"] = acc["last_signal_snaps"]
    avg["z_snaps"] = acc["z_snaps"]
    return avg

def average_disordered_results(disordered_results: list[dict]) -> dict:
    if not disordered_results:
        raise ValueError("No disordered realizations to average")

    n_dis = len(disordered_results)
    keys_maps = ["Ii_output", "Is_output", "Ip_output", "Itot_output"]
    avg = {}
    for key in keys_maps:
        avg[key] = sum(r[key] for r in disordered_results) / n_dis

    # MATLAB averages P over realizations, then w_eff=1/sqrt(<P>)
    P_total_avg = np.mean([r["P_output_total"] for r in disordered_results])
    P_signal_avg = np.mean([r["P_output_signal"] for r in disordered_results])
    P_idler_avg = np.mean([r["P_output_idler"] for r in disordered_results])
    avg["P_output_total"] = P_total_avg
    avg["P_output_signal"] = P_signal_avg
    avg["P_output_idler"] = P_idler_avg
    avg["w_eff_output_total"] = 0.0 if P_total_avg <= 0 else 1.0 / np.sqrt(P_total_avg)
    avg["w_eff_output_signal"] = 0.0 if P_signal_avg <= 0 else 1.0 / np.sqrt(P_signal_avg)
    avg["w_eff_output_idler"] = 0.0 if P_idler_avg <= 0 else 1.0 / np.sqrt(P_idler_avg)

    # Average stored density frames
    for key in ["Ii_along_z", "Is_along_z", "Ip_along_z", "Itot_along_z"]:
        avg[key] = sum(r[key] for r in disordered_results) / n_dis

    # Average photon numbers
    avg["Ni_along_z"] = sum(r["Ni_along_z"] for r in disordered_results) / n_dis
    avg["Ns_along_z"] = sum(r["Ns_along_z"] for r in disordered_results) / n_dis

    # Average P along z over realizations, then convert to w_eff, MATLAB style.
    n_frames = disordered_results[0]["Itot_along_z"].shape[0]
    P_total_along = np.zeros(n_frames)
    P_signal_along = np.zeros(n_frames)
    P_idler_along = np.zeros(n_frames)
    for r in disordered_results:
        P_total_along += np.array([P_participation(r["Itot_along_z"][j]) for j in range(n_frames)])
        P_signal_along += np.array([P_participation(r["Is_along_z"][j]) for j in range(n_frames)])
        P_idler_along += np.array([P_participation(r["Ii_along_z"][j]) for j in range(n_frames)])
    P_total_along /= n_dis
    P_signal_along /= n_dis
    P_idler_along /= n_dis
    avg["w_eff_total_along_z"] = np.array([0.0 if P <= 0 else 1.0 / np.sqrt(P) for P in P_total_along])
    avg["w_eff_signal_along_z"] = np.array([0.0 if P <= 0 else 1.0 / np.sqrt(P) for P in P_signal_along])
    avg["w_eff_idler_along_z"] = np.array([0.0 if P <= 0 else 1.0 / np.sqrt(P) for P in P_idler_along])

    avg["z_frames"] = disordered_results[0]["z_frames"]
    # Keep last disordered pump/idler/signal snapshots like MATLAB often keeps last pump realization.
    avg["pump_snaps"] = disordered_results[-1]["pump_snaps"]
    avg["idler_snaps"] = disordered_results[-1]["idler_snaps"]
    avg["signal_snaps"] = disordered_results[-1]["signal_snaps"]
    avg["z_snaps"] = disordered_results[-1]["z_snaps"]
    return avg


def save_npz(angle_idx: int, alpha_angle_current: float, ordered: dict, disordered: dict):
    if not SAVE_NPZ:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"results_angle_{alpha_angle_current:.1f}deg_idx_{angle_idx:02d}.npz"
    np.savez_compressed(
        path,
        alpha_angle_deg=float(alpha_angle_current),
        fixed_average_power_W=FIXED_AVERAGE_POWER_W,
        fixed_peak_power_W=FIXED_PEAK_POWER_W,
        x=x, y=y, z=z,
        z_frames=ordered["z_frames"],
        n_p=n_p, n_i=n_i, n_s=n_s,
        lambda_p=lambda_p, lambda_i=lambda_i, lambda_s=lambda_s,
        Lambda=Lambda, delta_k=delta_k,
        ordered_Ii_output=ordered["Ii_output"],
        ordered_Is_output=ordered["Is_output"],
        ordered_Ip_output=ordered["Ip_output"],
        ordered_Itot_output=ordered["Itot_output"],
        disordered_Ii_output=disordered["Ii_output"],
        disordered_Is_output=disordered["Is_output"],
        disordered_Ip_output=disordered["Ip_output"],
        disordered_Itot_output=disordered["Itot_output"],
        ordered_w_eff_total=ordered["w_eff_output_total"],
        disordered_w_eff_total=disordered["w_eff_output_total"],
        ordered_w_eff_total_along_z=ordered["w_eff_total_along_z"],
        disordered_w_eff_total_along_z=disordered["w_eff_total_along_z"],
        ordered_Ni_along_z=ordered["Ni_along_z"],
        ordered_Ns_along_z=ordered["Ns_along_z"],
        disordered_Ni_along_z=disordered["Ni_along_z"],
        disordered_Ns_along_z=disordered["Ns_along_z"],
    )
    print(f"  saved data: {path}")


def run_all():
    print("============================================================")
    print("MATLAB-style Python SFG / 2D biprism pump-shaped localization simulation")
    print("============================================================")
    print(f"Grid: Nx={Nx}, Ny={Ny}, Nz={Nz}, dx={dx:g}, dy={dy:g}, dz={dz:g}")
    print(f"z range: {z[0]*1e3:.3f} mm to {z[-1]*1e3:.3f} mm")
    print(f"n_p={n_p:.9f}, n_i={n_i:.9f}, n_s={n_s:.9f}")
    print(f"lambda_s={lambda_s*1e9:.3f} nm")
    print(f"delta_k={delta_k:.6e} 1/m, Lambda={Lambda*1e6:.6f} um")
    print(f"2D biprism: axis={BIPRISM_AXIS}, alpha sweep={BIPRISM_ANGLE_DEG_VEC[0]:.1f}..{BIPRISM_ANGLE_DEG_VEC[-1]:.1f} deg, step=0.1 deg, f1={f1*1e3:.1f} mm, f2={f2*1e3:.1f} mm")
    print(f"Fixed pump average power={FIXED_AVERAGE_POWER_W*1e3:.1f} mW, fixed peak power={FIXED_PEAK_POWER_W:.6g} W")
    print(f"Double circular filter: enabled={USE_DOUBLE_CIRCULAR_FILTER}, radius={DOUBLE_FILTER_RADIUS*1e3:.3f} mm, side={DOUBLE_FILTER_PEAK_SIDE}")
    print(f"Nonlinear: MATLAB_EULER={USE_MATLAB_EULER_NONLINEAR}, RK4_UNDEPLETED={USE_RK4_UNDEPLETED_NONLINEAR}, PUMP_DEPLETION={USE_PUMP_DEPLETION}")
    print(f"Signal init zero: {SIGNAL_INIT_ZERO}  (False is exact MATLAB for freq=3)")
    print(f"PROPAGATION_SIGN={PROPAGATION_SIGN}")
    print("============================================================")

    if SAVE_FIGURES or SAVE_NPZ:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    for iang, alpha_angle_current in enumerate(BIPRISM_ANGLE_DEG_VEC):
        peak_power = FIXED_PEAK_POWER_W
        power_label = f"Pavg={FIXED_AVERAGE_POWER_W*1e3:.3f} mW, Ppeak={peak_power:.6g} W, alpha={alpha_angle_current:.1f} deg"
        print(f"\nANGLE INDEX {iang+1}/{len(BIPRISM_ANGLE_DEG_VEC)} | {power_label}")
        print("Pump shaping - starting...")

        disordered_pump_diag = None
        disordered_acc = make_disordered_accumulator()

        # Realization 0 is the ordered/no-disorder reference, so keep it serial.
        print(f"\n  ordered realization 1/{N_REALIZATION}")
        rng0 = np.random.default_rng(RNG_SEED_BASE + 100000 * iang + 0)
        ordered = run_one_realization(0, peak_power, rng0, alpha_angle_current=alpha_angle_current, want_pump_diagnostics=False)

        if N_REALIZATION <= 1:
            # If N_REALIZATION=1, make a dummy disordered copy to avoid crashes.
            print("WARNING: no disordered realizations; copying ordered results into disordered diagnostics")
            accumulate_disordered_result(disordered_acc, ordered)
        else:
            # Run the first disordered realization serially so we can keep pump-generation diagnostics.
            print(f"\n  first disordered realization 2/{N_REALIZATION}  (keeps pump diagnostics)")
            rng1 = np.random.default_rng(RNG_SEED_BASE + 100000 * iang + 1)
            first_disordered = run_one_realization(1, peak_power, rng1, alpha_angle_current=alpha_angle_current, want_pump_diagnostics=True)
            accumulate_disordered_result(disordered_acc, first_disordered)
            disordered_pump_diag = first_disordered["pump_diag"]

            remaining_realizations = list(range(2, N_REALIZATION))

            if USE_MULTIPROCESSING and remaining_realizations:
                print(f"\n  running {len(remaining_realizations)} disordered realizations in parallel with N_WORKERS={N_WORKERS}")
                worker_args = [(iang, alpha_angle_current, peak_power, realization) for realization in remaining_realizations]
                t_parallel = time.time()
                completed = 0

                with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
                    futures = [executor.submit(run_disordered_worker, arg) for arg in worker_args]
                    for fut in as_completed(futures):
                        realization, res = fut.result()
                        accumulate_disordered_result(disordered_acc, res)
                        completed += 1
                        if completed == 1 or completed % max(1, len(remaining_realizations) // 10) == 0 or completed == len(remaining_realizations):
                            elapsed = time.time() - t_parallel
                            print(f"    parallel completed {completed}/{len(remaining_realizations)} disordered realizations | elapsed {elapsed:.1f} s")
            else:
                for realization in remaining_realizations:
                    print(f"\n  disordered realization {realization+1}/{N_REALIZATION}")
                    rng = np.random.default_rng(RNG_SEED_BASE + 100000 * iang + realization)
                    res = run_one_realization(realization, peak_power, rng, alpha_angle_current=alpha_angle_current, want_pump_diagnostics=False)
                    accumulate_disordered_result(disordered_acc, res)

        disordered = finalize_disordered_accumulator(disordered_acc)

        print("\nLOCALIZATION SUMMARY using MATLAB definitions")
        print(f"  ordered    P_total(L)     = {ordered['P_output_total']:.6e} 1/m^2")
        print(f"  ordered    w_eff_total(L) = {ordered['w_eff_output_total']*1e6:.3f} um")
        print(f"  disordered <P_total(L)>   = {disordered['P_output_total']:.6e} 1/m^2")
        print(f"  disordered w_eff_total(L) = {disordered['w_eff_output_total']*1e6:.3f} um")
        print(f"  ordered    Ni(L)          = {ordered['Ni_along_z'][-1]:.6e} photons/s")
        print(f"  ordered    Ns(L)          = {ordered['Ns_along_z'][-1]:.6e} photons/s")
        print(f"  disordered Ni(L)          = {disordered['Ni_along_z'][-1]:.6e} photons/s")
        print(f"  disordered Ns(L)          = {disordered['Ns_along_z'][-1]:.6e} photons/s")

        save_npz(iang, alpha_angle_current, ordered, disordered)

        if PLOT_DIAGNOSTICS:
            # Pump-generation diagnostics for the first disordered realization.
            if disordered_pump_diag is not None:
                plot_pump_generation_diagnostics(
                    disordered_pump_diag,
                    n_p,
                    f"Disordered pump-generation diagnostics | {power_label}",
                    f"pump_generation_diagnostics_alpha_{alpha_angle_current:.1f}deg.png",
                )

            # Pump/idler/signal along crystal. Ordered and last/avg disordered.
            plot_along_crystal_snapshots(
                ordered["pump_snaps"], ordered["z_snaps"],
                f"Ordered pump along crystal | I/(hbar omega_p) | {power_label}",
                f"ordered_pump_along_crystal_alpha_{alpha_angle_current:.1f}deg.png",
            )
            plot_along_crystal_snapshots(
                ordered["idler_snaps"], ordered["z_snaps"],
                f"Ordered idler along crystal | I/(hbar omega_i) | {power_label}",
                f"ordered_idler_along_crystal_alpha_{alpha_angle_current:.1f}deg.png",
            )
            plot_along_crystal_snapshots(
                ordered["signal_snaps"], ordered["z_snaps"],
                f"Ordered signal along crystal | I/(hbar omega_s) | {power_label}",
                f"ordered_signal_along_crystal_alpha_{alpha_angle_current:.1f}deg.png",
            )
            plot_along_crystal_snapshots(
                disordered["pump_snaps"], disordered["z_snaps"],
                f"Disordered pump along crystal, last realization | I/(hbar omega_p) | {power_label}",
                f"disordered_pump_along_crystal_alpha_{alpha_angle_current:.1f}deg.png",
            )
            plot_along_crystal_snapshots(
                disordered["idler_snaps"], disordered["z_snaps"],
                f"Disordered idler along crystal, last realization | I/(hbar omega_i) | {power_label}",
                f"disordered_idler_along_crystal_alpha_{alpha_angle_current:.1f}deg.png",
            )
            plot_along_crystal_snapshots(
                disordered["signal_snaps"], disordered["z_snaps"],
                f"Disordered signal along crystal, last realization | I/(hbar omega_s) | {power_label}",
                f"disordered_signal_along_crystal_alpha_{alpha_angle_current:.1f}deg.png",
            )

            plot_output_maps(ordered, disordered, power_label, f"output_maps_alpha_{alpha_angle_current:.1f}deg.png")
            plot_photon_numbers(z, ordered, disordered, power_label, f"photon_numbers_alpha_{alpha_angle_current:.1f}deg.png")
            plot_weff(ordered["z_frames"], ordered, disordered, power_label, f"weff_along_z_alpha_{alpha_angle_current:.1f}deg.png")
            plot_log_profiles(ordered, disordered, power_label, f"log_profiles_alpha_{alpha_angle_current:.1f}deg.png")

        all_results.append({
            "ordered": ordered,
            "disordered": disordered,
            "Pavg_mW": float(FIXED_AVERAGE_POWER_W * 1e3),
            "Ppeak_W": float(peak_power),
            "alpha_angle_deg": float(alpha_angle_current),
            "power_label": power_label,
        })

    if PLOT_DIAGNOSTICS:
        make_combined_graphs_like_current_scripts(all_results)

    if PLOT_DIAGNOSTICS and SHOW_FIGURES_AT_END:
        plt.show()
    elif PLOT_DIAGNOSTICS:
        plt.close("all")

    print("\nDone.")
    print(f"Results folder: {OUT_DIR.resolve()}")
    return all_results


if __name__ == "__main__":
    run_all()
