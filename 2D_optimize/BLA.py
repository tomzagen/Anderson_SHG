from pathlib import Path

# ============================================================
# HOW TO USE
# ============================================================
# 1. Put this file in the SAME folder as:
#       optimized_cpu_parallel_biprism_with_timing.py
#
# 2. Run this file.
#
# 3. It will create:
#       biprism_mismatch_8cores.py
#
# 4. Run:
#       biprism_mismatch_8cores.py
#
# This keeps the 8-core parallel version and adds explicit exp(±i Δk z)
# mismatch factors in the nonlinear coupled equations.

SRC = Path("optimized_cpu_parallel_biprism_cores_matched.py")
DST = Path("biprism_mismatch_8cores.py")

if not SRC.exists():
    raise FileNotFoundError(
        f"Could not find {SRC}. Put this builder script in the same folder "
        f"as optimized_cpu_parallel_biprism_with_timing.py"
    )

text = SRC.read_text(encoding="utf-8")

# ------------------------------------------------------------
# 1. Add mismatch switch after PROPAGATION_SIGN
# ------------------------------------------------------------
old = """PROPAGATION_SIGN = -1.0
"""
new = """PROPAGATION_SIGN = -1.0

# Explicit phase-mismatch factor in the nonlinear coupled equations.
# For QPM/periodic poling, keep real delta_k and set this True.
# NOTE: this keeps the rest of the script unchanged, including carrier propagation.
USE_EXPLICIT_MISMATCH_PHASE = True
"""
if "USE_EXPLICIT_MISMATCH_PHASE" not in text:
    text = text.replace(old, new)

# ------------------------------------------------------------
# 2. Force 8 workers
# ------------------------------------------------------------
text = text.replace("N_WORKERS = 8", "N_WORKERS = 8")
text = text.replace("N_WORKERS = 4", "N_WORKERS = 8")
text = text.replace("N_WORKERS = 6", "N_WORKERS = 8")
text = text.replace("N_WORKERS = 10", "N_WORKERS = 8")
text = text.replace("N_WORKERS = 12", "N_WORKERS = 8")

# ------------------------------------------------------------
# 3. Rename output directory
# ------------------------------------------------------------
text = text.replace(
    'OUT_DIR = Path(f"2D_dx={dx}_real={N_REALIZATION}_alpha={alpha_angle}_with_filter")',
    'OUT_DIR = Path(f"2D_dx={dx}_real={N_REALIZATION}_alpha={alpha_angle}_with_filter_mismatch_8cores")',
)
text = text.replace(
    'OUT_DIR = Path(f"2D_dx={dx}_real={N_REALIZATION}_alpha={alpha_angle}_with_filter_parallel_timing")',
    'OUT_DIR = Path(f"2D_dx={dx}_real={N_REALIZATION}_alpha={alpha_angle}_with_filter_mismatch_8cores")',
)

# ------------------------------------------------------------
# 4. Replace undepleted RHS with z-dependent mismatch version
# ------------------------------------------------------------
old_rhs_start = text.find("def nonlinear_rhs_matlab_undepleted(")
if old_rhs_start == -1:
    raise RuntimeError("Could not find nonlinear_rhs_matlab_undepleted")

next_func_after_rhs = text.find("\ndef nonlinear_euler_matlab", old_rhs_start)
if next_func_after_rhs == -1:
    raise RuntimeError("Could not find nonlinear_euler_matlab after RHS")

new_rhs = '''def nonlinear_rhs_matlab_undepleted(
    E_p: np.ndarray,
    E_i: np.ndarray,
    E_s: np.ndarray,
    d_now: float,
    z_now: float,
):
    """
    Undepleted coupled equations with optional explicit phase mismatch.

    QPM/periodic poling model:
        real delta_k is kept
        d(z) flips sign with poling period Lambda
        exp(±i delta_k z) is included in the nonlinear source term

    NOTE:
        This keeps the rest of the script unchanged, including the carrier
        multiplication in propagate_crystal_with_carrier().
    """
    if USE_EXPLICIT_MISMATCH_PHASE:
        phase_i = np.exp(1j * delta_k * z_now)
        phase_s = np.exp(-1j * delta_k * z_now)
    else:
        phase_i = 1.0
        phase_s = 1.0

    dEi_dz = kappa_i * d_now * np.conj(E_p) * E_s * phase_i
    dEs_dz = kappa_s * np.conj(d_now) * E_p * E_i * phase_s
    return dEi_dz, dEs_dz
'''

text = text[:old_rhs_start] + new_rhs + text[next_func_after_rhs + 1:]

# ------------------------------------------------------------
# 5. Replace nonlinear_euler_matlab
# ------------------------------------------------------------
old_euler_start = text.find("def nonlinear_euler_matlab(")
if old_euler_start == -1:
    raise RuntimeError("Could not find nonlinear_euler_matlab")

next_func_after_euler = text.find("\ndef nonlinear_rk4_undepleted", old_euler_start)
if next_func_after_euler == -1:
    raise RuntimeError("Could not find nonlinear_rk4_undepleted after Euler")

new_euler = '''def nonlinear_euler_matlab(
    E_p: np.ndarray,
    E_i: np.ndarray,
    E_s: np.ndarray,
    d_now: float,
    z_now: float,
):
    dEi_dz, dEs_dz = nonlinear_rhs_matlab_undepleted(E_p, E_i, E_s, d_now, z_now)
    E_i_new = E_i + dEi_dz * dz
    E_s_new = E_s + dEs_dz * dz
    return E_p, E_i_new, E_s_new
'''

text = text[:old_euler_start] + new_euler + text[next_func_after_euler + 1:]

# ------------------------------------------------------------
# 6. Replace nonlinear_rk4_undepleted
# ------------------------------------------------------------
old_rk4_start = text.find("def nonlinear_rk4_undepleted(")
if old_rk4_start == -1:
    raise RuntimeError("Could not find nonlinear_rk4_undepleted")

next_func_after_rk4 = text.find("\ndef nonlinear_rk4_depleted_not_matlab", old_rk4_start)
if next_func_after_rk4 == -1:
    raise RuntimeError("Could not find nonlinear_rk4_depleted_not_matlab after RK4")

new_rk4 = '''def nonlinear_rk4_undepleted(
    E_p: np.ndarray,
    E_i: np.ndarray,
    E_s: np.ndarray,
    d_now: float,
    z_now: float,
):
    """
    RK4 for undepleted nonlinear step with z-dependent mismatch phase.

    For the sub-steps, the field values are advanced, while the mismatch phase
    is evaluated at z, z+dz/2, z+dz/2, z+dz.
    """
    k1i, k1s = nonlinear_rhs_matlab_undepleted(E_p, E_i, E_s, d_now, z_now)

    k2i, k2s = nonlinear_rhs_matlab_undepleted(
        E_p,
        E_i + 0.5 * dz * k1i,
        E_s + 0.5 * dz * k1s,
        d_now,
        z_now + 0.5 * dz,
    )

    k3i, k3s = nonlinear_rhs_matlab_undepleted(
        E_p,
        E_i + 0.5 * dz * k2i,
        E_s + 0.5 * dz * k2s,
        d_now,
        z_now + 0.5 * dz,
    )

    k4i, k4s = nonlinear_rhs_matlab_undepleted(
        E_p,
        E_i + dz * k3i,
        E_s + dz * k3s,
        d_now,
        z_now + dz,
    )

    E_i_new = E_i + (dz / 6.0) * (k1i + 2 * k2i + 2 * k3i + k4i)
    E_s_new = E_s + (dz / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s)
    return E_p, E_i_new, E_s_new
'''

text = text[:old_rk4_start] + new_rk4 + text[next_func_after_rk4 + 1:]

# ------------------------------------------------------------
# 7. Replace nonlinear_step
# ------------------------------------------------------------
old_step_start = text.find("def nonlinear_step(")
if old_step_start == -1:
    raise RuntimeError("Could not find nonlinear_step")

next_section_after_step = text.find("\n# ============================================================\n# DIAGNOSTIC", old_step_start)
if next_section_after_step == -1:
    raise RuntimeError("Could not find diagnostics section after nonlinear_step")

new_step = '''def nonlinear_step(
    E_p: np.ndarray,
    E_i: np.ndarray,
    E_s: np.ndarray,
    d_now: float,
    z_now: float,
):
    if USE_PUMP_DEPLETION:
        return nonlinear_rk4_depleted_not_matlab(E_p, E_i, E_s)
    if USE_RK4_UNDEPLETED_NONLINEAR:
        return nonlinear_rk4_undepleted(E_p, E_i, E_s, d_now, z_now)
    return nonlinear_euler_matlab(E_p, E_i, E_s, d_now, z_now)
'''

text = text[:old_step_start] + new_step + text[next_section_after_step:]

# ------------------------------------------------------------
# 8. Patch main propagation loop call
# ------------------------------------------------------------
old_call = "E_p, E_i, E_s = nonlinear_step(E_p, E_i, E_s, d_now)"
new_call = """z_now = z[n]
        E_p, E_i, E_s = nonlinear_step(E_p, E_i, E_s, d_now, z_now)"""

if old_call not in text:
    print("WARNING: Did not find old nonlinear_step call exactly. Checking if already patched.")
    if "nonlinear_step(E_p, E_i, E_s, d_now, z_now)" not in text:
        raise RuntimeError("Could not patch nonlinear_step call")
else:
    text = text.replace(old_call, new_call)

# ------------------------------------------------------------
# 9. Add print line in run_all header
# ------------------------------------------------------------
old_print = 'print(f"PROPAGATION_SIGN={PROPAGATION_SIGN}")'
new_print = '''print(f"PROPAGATION_SIGN={PROPAGATION_SIGN}")
    print(f"Explicit mismatch phase in nonlinear RHS: {USE_EXPLICIT_MISMATCH_PHASE}")'''
if "Explicit mismatch phase in nonlinear RHS" not in text:
    text = text.replace(old_print, new_print)

DST.write_text(text, encoding="utf-8")

print("=" * 70)
print(f"Created: {DST.resolve()}")
print("=" * 70)
print("Now run:")
print(f"    {DST.name}")
print()
print("Recommended first test:")
print("    N_REALIZATION = 5")
print("    N_WORKERS = 4")
print()
print("Final run:")
print("    N_REALIZATION = 300")
print("    N_WORKERS = 8")
print("=" * 70)