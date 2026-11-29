
"""
Grid and domain convergence study for Be+ FEM-UHF.

Two independent studies:

1. fixed_box:
   Refine the FEM mesh while keeping the physical domain unchanged.

2. expanding_box:
   Increase the physical domain while approximately preserving
   the mesh resolution near the nucleus.

The script writes CSV files and performs Richardson-style fits.

Atomic units throughout.
"""

import csv
import time
from pathlib import Path

import numpy as np

from grid.mesh import make_atomic_mesh
from scf.system import ElectronicSystem
from scf.fem_uhf import run_uhf_fem


# ============================================================
# Configuration
# ============================================================

Z = 4.0
N_ALPHA = 1
N_BETA = 2
B_FIELD = 0.0

M_VALUES = np.array([0], dtype=int)

OCC_ALPHA = {0: 1}
OCC_BETA = {0: 2}

N_ORBITALS_ALPHA = 12
N_ORBITALS_BETA = 12

QUADRATURE_ORDER = 8

MAX_ITERATIONS = 300
ENERGY_TOLERANCE = 1e-10
GRADIENT_TOLERANCE = 1e-6

# Fixed physical domain study.
FIXED_BOX_GRIDS = [
    80,
    120,
    160,
    200,
    240,
    280,
    320,
]

# Expanding domain study.
# Both mesh size and map scale are increased.
DOMAIN_SCALES = [
    0.75,
    1.00,
    1.25,
    1.50,
]

REFERENCE_N = 240

# Atomic mesh map parameters.
A_RHO = 1.0
A_Z = 1.0
MAP_B = 0.5
T_MAX = 0.98

OUTPUT_DIR = Path("results/grid_convergence")


# ============================================================
# Helpers
# ============================================================

def make_mesh(n, scale=1.0):
    rho_mesh, z_mesh = make_atomic_mesh(
        n_rho=n,
        n_z=n,
        A_rho=A_RHO * scale,
        A_z=A_Z * scale,
        b=MAP_B,
        t_rho_max=T_MAX,
        t_z_max=T_MAX,
    )

    return rho_mesh, z_mesh


def get_mesh_info(rho_nodes, z_nodes):
    dr = np.diff(rho_nodes)
    dz = np.diff(z_nodes)

    rho_max = float(np.max(rho_nodes))
    z_min = float(np.min(z_nodes))
    z_max = float(np.max(z_nodes))

    # Effective mesh spacing.
    # This is a characteristic scale, not a rigorous FEM error norm.
    h_rho = float(np.max(dr))
    h_z = float(np.max(dz))
    h_eff = float(np.sqrt(h_rho * h_z))

    # Local resolution near the nucleus.
    i_rho = np.argmin(np.abs(rho_nodes))
    i_z = np.argmin(np.abs(z_nodes))

    dr_origin = (
        float(dr[0])
        if i_rho == 0
        else float(dr[min(i_rho, len(dr) - 1)])
    )

    dz_origin = float(dz[min(i_z, len(dz) - 1)])

    # Conservative radius for the monopole correction.
    r_boundary = min(
        rho_max,
        abs(z_min),
        abs(z_max),
    )

    return {
        "rho_max": rho_max,
        "z_min": z_min,
        "z_max": z_max,
        "h_rho_max": h_rho,
        "h_z_max": h_z,
        "h_eff": h_eff,
        "dr_near_origin": dr_origin,
        "dz_near_origin": dz_origin,
        "R_boundary": r_boundary,
    }


def run_one_calculation(n, scale, label):
    rho_mesh, z_mesh = make_mesh(n, scale)

    rho_nodes = rho_mesh.physical
    z_nodes = z_mesh.physical

    mesh_info = get_mesh_info(rho_nodes, z_nodes)

    system = ElectronicSystem(
        Z=Z,
        n_alpha=N_ALPHA,
        n_beta=N_BETA,
        B=B_FIELD,
    )

    print("\n" + "=" * 78)
    print(f"{label}: N = {n}, scale = {scale:.3f}")
    print("=" * 78)

    print(
        f"Domain: rho_max={mesh_info['rho_max']:.6f}, "
        f"z=[{mesh_info['z_min']:.6f}, "
        f"{mesh_info['z_max']:.6f}]"
    )

    print(
        f"Mesh spacing: h_rho_max={mesh_info['h_rho_max']:.6e}, "
        f"h_z_max={mesh_info['h_z_max']:.6e}, "
        f"h_eff={mesh_info['h_eff']:.6e}"
    )

    print(
        f"Near-origin spacing: "
        f"dr={mesh_info['dr_near_origin']:.6e}, "
        f"dz={mesh_info['dz_near_origin']:.6e}"
    )

    start = time.perf_counter()

    result = run_uhf_fem(
        system=system,
        rho_nodes=rho_nodes,
        z_nodes=z_nodes,
        m_values=M_VALUES,

        occupations_alpha=OCC_ALPHA,
        occupations_beta=OCC_BETA,

        n_orbitals_alpha=N_ORBITALS_ALPHA,
        n_orbitals_beta=N_ORBITALS_BETA,

        quadrature_order=QUADRATURE_ORDER,

        max_iterations=MAX_ITERATIONS,
        energy_tolerance=ENERGY_TOLERANCE,
        gradient_tolerance=GRADIENT_TOLERANCE,

        parity_by_m={0: "even"},
        initial_step=1.0,
        verbose=True,
    )

    elapsed = time.perf_counter() - start

    # For N=3 electrons, the explicit constant monopole
    # correction contributes N(N-1)/(2 R_boundary) = 3/R_boundary.
    n_electrons = N_ALPHA + N_BETA

    boundary_shift = (
        n_electrons * (n_electrons - 1)
        / (2.0 * mesh_info["R_boundary"])
    )

    energy = float(result.energy)

    # Diagnostic energy with the explicit constant monopole
    # contribution subtracted. This does NOT remove all
    # finite-domain errors.
    energy_without_constant_shift = energy - boundary_shift

    row = {
        "label": label,
        "n": n,
        "scale": scale,

        **mesh_info,

        "energy": energy,
        "boundary_shift": boundary_shift,
        "energy_minus_boundary_shift": energy_without_constant_shift,

        "iterations": int(result.iterations),
        "gradient_norm": float(result.gradient_norm),
        "converged": bool(result.converged),
        "elapsed_seconds": elapsed,
    }

    print("\nResult:")
    print(f"Converged:       {row['converged']}")
    print(f"Iterations:      {row['iterations']}")
    print(f"Energy:          {energy:.12f} Ha")
    print(f"Boundary shift:  {boundary_shift:.12f} Ha")
    print(
        "E - shift:       "
        f"{energy_without_constant_shift:.12f} Ha"
    )
    print(f"Gradient:        {row['gradient_norm']:.3e}")
    print(f"Elapsed:         {elapsed:.2f} s")

    if not result.converged:
        print(
            "\nWARNING: SCF did not converge. "
            "Do not use this energy for grid extrapolation."
        )

    return row


# ============================================================
# CSV
# ============================================================

def save_csv(rows, filename):
    if not rows:
        return

    filename.parent.mkdir(parents=True, exist_ok=True)

    with filename.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {filename}")


# ============================================================
# Convergence analysis
# ============================================================

def fit_energy(rows, energy_key="energy"):
    """
    Fit E(h) = E_inf + c*h^2 + d*h^4.

    Uses only converged calculations.
    """

    valid = [
        r for r in rows
        if r["converged"]
        and np.isfinite(r[energy_key])
    ]

    if len(valid) < 3:
        print("Not enough converged points for quadratic fit.")
        return None

    h = np.array([r["h_eff"] for r in valid])
    energy = np.array([r[energy_key] for r in valid])

    x = h**2

    # Fit E = E_inf + c*x + d*x^2.
    coefficients = np.polyfit(x, energy, deg=2)

    d, c, e_inf = coefficients

    fitted = np.polyval(coefficients, x)
    residuals = energy - fitted

    print("\n" + "-" * 78)
    print(f"Fit for {energy_key}:")
    print("-" * 78)

    print(f"E_inf = {e_inf:.12f} Ha")
    print(f"c     = {c:.8e}")
    print(f"d     = {d:.8e}")
    print(f"RMS residual = {np.sqrt(np.mean(residuals**2)):.3e} Ha")

    # Also fit a first-order polynomial in h^2.
    linear = np.polyfit(x, energy, deg=1)
    linear_e_inf = float(linear[1])

    print(f"Linear-in-h² E_inf = {linear_e_inf:.12f} Ha")

    return {
        "E_inf": float(e_inf),
        "linear_E_inf": linear_e_inf,
        "c": float(c),
        "d": float(d),
        "rms": float(np.sqrt(np.mean(residuals**2))),
    }


def print_neighbor_differences(rows, energy_key="energy"):
    valid = sorted(
        [
            r for r in rows
            if r["converged"]
        ],
        key=lambda r: r["h_eff"],
        reverse=True,
    )

    print("\nNeighboring-grid energy differences:")
    print(
        f"{'N':>8} {'h_eff':>14} "
        f"{'E (Ha)':>20} {'Delta E (Ha)':>18}"
    )

    previous = None

    for r in valid:
        if previous is None:
            delta = float("nan")
        else:
            delta = r[energy_key] - previous[energy_key]

        print(
            f"{r['n']:8d} "
            f"{r['h_eff']:14.6e} "
            f"{r[energy_key]:20.12f} "
            f"{delta:18.8e}"
        )

        previous = r


# ============================================================
# Study 1: fixed physical box
# ============================================================

def fixed_box_study():
    print("\n\n")
    print("#" * 78)
    print("STUDY 1: FIXED PHYSICAL BOX")
    print("#" * 78)

    rows = []

    for n in FIXED_BOX_GRIDS:
        row = run_one_calculation(
            n=n,
            scale=1.0,
            label="fixed_box",
        )
        rows.append(row)

        save_csv(
            rows,
            OUTPUT_DIR / "fixed_box.csv",
        )

    print_neighbor_differences(rows, "energy")

    fit_raw = fit_energy(rows, "energy")
    fit_corrected = fit_energy(
        rows,
        "energy_minus_boundary_shift",
    )

    return rows, fit_raw, fit_corrected


# ============================================================
# Study 2: expanding physical box
# ============================================================

def expanding_box_study():
    print("\n\n")
    print("#" * 78)
    print("STUDY 2: EXPANDING PHYSICAL BOX")
    print("#" * 78)

    rows = []

    for scale in DOMAIN_SCALES:
        # Keep approximate physical spacing by scaling
        # the number of intervals together with the domain.
        n = max(
            20,
            int(round(REFERENCE_N * scale)),
        )

        row = run_one_calculation(
            n=n,
            scale=scale,
            label="expanding_box",
        )
        rows.append(row)

        save_csv(
            rows,
            OUTPUT_DIR / "expanding_box.csv",
        )

    print_neighbor_differences(rows, "energy")

    return rows


# ============================================================
# Main
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Be+ FEM-UHF convergence study")
    print(f"Z = {Z}")
    print(f"N_alpha = {N_ALPHA}")
    print(f"N_beta = {N_BETA}")
    print(f"B = {B_FIELD}")
    print(f"m sectors = {M_VALUES.tolist()}")

    fixed_rows, fit_raw, fit_corrected = fixed_box_study()

    expanding_rows = expanding_box_study()

    print("\n\n")
    print("#" * 78)
    print("FINAL SUMMARY")
    print("#" * 78)

    print("\nFixed-box raw-energy extrapolation:")
    print(fit_raw)

    print("\nFixed-box corrected-energy extrapolation:")
    print(fit_corrected)

    print("\nResults are stored in:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
