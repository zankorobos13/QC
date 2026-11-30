"""
Controlled FEM-UHF benchmark for Be+.

Purpose
-------
1. Check repeatability of the 80x80 calculation.
2. Compare 80, 100, 120 and 160 grids with identical physical map parameters.
3. Record occupied-orbital moments and z-parity diagnostics, not only total energy.

Run from the QC project root:
    python benchmarks/11_uhf_grid_diagnostics.py

The mesh convention is inherited from grid.mesh.make_atomic_mesh:
n_rho/n_z are numbers of intervals, so the returned arrays contain n+1 nodes.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from grid.mesh import make_atomic_mesh
from scf.system import ElectronicSystem
from scf.fem_uhf import run_uhf_fem
from operators.fem import shape_functions
from numpy.polynomial.legendre import leggauss


# ---------------------------------------------------------------------
# Physical system and numerical settings
# ---------------------------------------------------------------------

Z = 4.0
N_ALPHA = 1
N_BETA = 2
B_FIELD = 0.0

M_VALUES = np.array([0], dtype=int)
OCC_ALPHA = {0: 1}
OCC_BETA = {0: 2}

N_ORBITALS_ALPHA = 12
N_ORBITALS_BETA = 12

# Keep these fixed in every run. Do not mix this benchmark with a
# quadrature-order or mapping-parameter sweep.
A_RHO = 1.0
A_Z = 1.0
MAP_B = 0.5
T_MAX = 0.98
QUADRATURE_ORDER = 8

MAX_ITERATIONS = 300
ENERGY_TOLERANCE = 1.0e-10
GRADIENT_TOLERANCE = 1.0e-8

# Two identical 80x80 runs test repeatability.
# Then refine the grid without changing the physical box/map.
RUNS = [
    ("repeat_80_a", 80),
    ("repeat_80_b", 80),
    ("grid_100", 100),
    ("grid_120", 120),
    ("grid_160", 160),
]

REFERENCE_ENERGY = -14.27747000  # Published Be+ HF reference, Ha
OUTPUT_DIR = Path("results/uhf_grid_diagnostics")
CSV_PATH = OUTPUT_DIR / "uhf_grid_diagnostics.csv"


# ---------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------

def _fem_integral(field: np.ndarray, rho: np.ndarray, z: np.ndarray,
                  quadrature_order: int = QUADRATURE_ORDER) -> float:
    """Integrate a nodal Q1 FEM field with element Gauss quadrature.

    This is the same bilinear interpolation and cylindrical measure used
    when assembling the FEM overlap matrix. Unlike nodal trapezoids, it
    computes the norm represented by the finite-element function.
    """
    points, weights = leggauss(quadrature_order)
    total = 0.0
    for i in range(len(rho) - 1):
        dr = rho[i + 1] - rho[i]
        for j in range(len(z) - 1):
            dz = z[j + 1] - z[j]
            local = np.asarray([
                field[i, j], field[i + 1, j],
                field[i, j + 1], field[i + 1, j + 1],
            ])
            jac = 0.25 * dr * dz
            for a, xi in enumerate(points):
                for b, eta in enumerate(points):
                    N, _, _ = shape_functions(xi, eta)
                    rho_q = rho[i] + 0.5 * (xi + 1.0) * dr
                    value = np.dot(N, local)
                    total += (weights[a] * weights[b] * jac * rho_q
                              * float(np.real(value)))
    return float(total)


def _fem_norm_integral(psi: np.ndarray, rho: np.ndarray, z: np.ndarray,
                       quadrature_order: int = QUADRATURE_ORDER) -> float:
    """Integrate |psi_h|^2, interpolating psi itself with Q1 shape functions."""
    points, weights = leggauss(quadrature_order)
    total = 0.0
    for i in range(len(rho) - 1):
        dr = rho[i + 1] - rho[i]
        for j in range(len(z) - 1):
            dz = z[j + 1] - z[j]
            local = np.asarray([
                psi[i, j], psi[i + 1, j],
                psi[i, j + 1], psi[i + 1, j + 1],
            ])
            jac = 0.25 * dr * dz
            for a, xi in enumerate(points):
                rho_q = rho[i] + 0.5 * (xi + 1.0) * dr
                for b, eta in enumerate(points):
                    N, _, _ = shape_functions(xi, eta)
                    psi_q = np.dot(N, local)
                    total += (weights[a] * weights[b] * jac * rho_q
                              * float(abs(psi_q) ** 2))
    return float(total)


def orbital_diagnostics(
    psi: np.ndarray,
    rho: np.ndarray,
    z: np.ndarray,
) -> dict[str, float]:
    """Compute Q1-FEM norm, moments and reflection-parity residual."""
    density = np.abs(psi) ** 2
    norm = _fem_norm_integral(psi, rho, z)

    if norm <= 0.0 or not np.isfinite(norm):
        return {
            "norm": norm,
            "z_mean": float("nan"),
            "z2_mean": float("nan"),
            "rho2_mean": float("nan"),
            "even_residual": float("nan"),
            "odd_residual": float("nan"),
        }

    # Integrate the FEM-interpolated density multiplied by the coordinate.
    # Coordinate factors are evaluated at the Gauss points, not at nodes.
    points, weights = leggauss(QUADRATURE_ORDER)
    moments = np.zeros(3, dtype=float)
    for i in range(len(rho) - 1):
        dr = rho[i + 1] - rho[i]
        for j in range(len(z) - 1):
            dz = z[j + 1] - z[j]
            local = np.asarray([
                psi[i, j], psi[i + 1, j],
                psi[i, j + 1], psi[i + 1, j + 1],
            ])
            jac = 0.25 * dr * dz
            for a, xi in enumerate(points):
                rho_q = rho[i] + 0.5 * (xi + 1.0) * dr
                for b, eta in enumerate(points):
                    z_q = z[j] + 0.5 * (eta + 1.0) * dz
                    N, _, _ = shape_functions(xi, eta)
                    psi_q = np.dot(N, local)
                    w = weights[a] * weights[b] * jac * rho_q * abs(psi_q) ** 2
                    moments += w * np.asarray([z_q, z_q * z_q, rho_q * rho_q])

    reflected = psi[:, ::-1]
    even_residual = np.sqrt(
        _fem_norm_integral(psi - reflected, rho, z) / (4.0 * norm)
    )
    odd_residual = np.sqrt(
        _fem_norm_integral(psi + reflected, rho, z) / (4.0 * norm)
    )
    return {
        "norm": norm,
        "z_mean": float(moments[0] / norm),
        "z2_mean": float(moments[1] / norm),
        "rho2_mean": float(moments[2] / norm),
        "even_residual": float(even_residual),
        "odd_residual": float(odd_residual),
    }

def mesh_diagnostics(rho: np.ndarray, z: np.ndarray) -> dict[str, float]:
    dr = np.diff(rho)
    dz = np.diff(z)
    ir = int(np.argmin(np.abs(rho)))
    iz = int(np.argmin(np.abs(z)))

    return {
        "rho_max": float(rho[-1]),
        "z_min": float(z[0]),
        "z_max": float(z[-1]),
        "dr_near_origin": float(dr[min(ir, len(dr) - 1)]),
        "dz_near_origin": float(dz[min(iz, len(dz) - 1)]),
        "dr_max": float(np.max(dr)),
        "dz_max": float(np.max(dz)),
    }


def add_spin_orbital_diagnostics(
    row: dict,
    result,
    spin: str,
    occupations: dict[int, int],
    rho: np.ndarray,
    z: np.ndarray,
) -> None:
    orbital_map = (
        result.orbitals_alpha if spin == "alpha" else result.orbitals_beta
    )

    for m, n_occ in occupations.items():
        orbitals = orbital_map[m]  # (n_orbitals, n_rho, n_z)
        for i in range(n_occ):
            diag = orbital_diagnostics(orbitals[i], rho, z)
            prefix = f"{spin}_m{m}_occ{i + 1}"
            for key, value in diag.items():
                row[f"{prefix}_{key}"] = value


# ---------------------------------------------------------------------
# Calculation
# ---------------------------------------------------------------------

def run_case(label: str, n: int) -> dict:
    rho_mesh, z_mesh = make_atomic_mesh(
        n_rho=n,
        n_z=n,
        A_rho=A_RHO,
        A_z=A_Z,
        b=MAP_B,
        t_rho_max=T_MAX,
        t_z_max=T_MAX,
    )
    rho = rho_mesh.physical
    z = z_mesh.physical

    system = ElectronicSystem(
        Z=Z,
        n_alpha=N_ALPHA,
        n_beta=N_BETA,
        B=B_FIELD,
    )

    print("\n" + "=" * 76)
    print(f"{label}: {n} x {n} intervals ({len(rho)} x {len(z)} nodes)")
    print("=" * 76)
    print(
        f"Domain: rho=[{rho[0]:.6g}, {rho[-1]:.6g}], "
        f"z=[{z[0]:.6g}, {z[-1]:.6g}]"
    )

    start = time.perf_counter()
    result = run_uhf_fem(
        system=system,
        rho_nodes=rho,
        z_nodes=z,
        m_values=M_VALUES,
        occupations_alpha=OCC_ALPHA,
        occupations_beta=OCC_BETA,
        parity_by_m={0: "even"},
        n_orbitals_alpha=N_ORBITALS_ALPHA,
        n_orbitals_beta=N_ORBITALS_BETA,
        quadrature_order=QUADRATURE_ORDER,
        max_iterations=MAX_ITERATIONS,
        energy_tolerance=ENERGY_TOLERANCE,
        gradient_tolerance=GRADIENT_TOLERANCE,
        initial_step=1.0,
        verbose=True,
    )
    elapsed = time.perf_counter() - start

    energy = float(result.energy)
    row = {
        "label": label,
        "n_intervals": n,
        "n_rho_nodes": len(rho),
        "n_z_nodes": len(z),
        **mesh_diagnostics(rho, z),
        "A_rho": A_RHO,
        "A_z": A_Z,
        "b": MAP_B,
        "t_max": T_MAX,
        "quadrature_order": QUADRATURE_ORDER,
        "energy": energy,
        "reference_energy": REFERENCE_ENERGY,
        "energy_error": energy - REFERENCE_ENERGY,
        "abs_energy_error": abs(energy - REFERENCE_ENERGY),
        "iterations": int(result.iterations),
        "gradient_norm": float(result.gradient_norm),
        "converged": bool(result.converged),
        "elapsed_seconds": elapsed,
    }

    add_spin_orbital_diagnostics(row, result, "alpha", OCC_ALPHA, rho, z)
    add_spin_orbital_diagnostics(row, result, "beta", OCC_BETA, rho, z)

    print(f"\nEnergy:        {energy:.12f} Ha")
    print(f"Reference:     {REFERENCE_ENERGY:.12f} Ha")
    print(f"Signed error:  {energy - REFERENCE_ENERGY:+.8e} Ha")
    print(f"Converged:     {result.converged}")
    print(f"Iterations:    {result.iterations}")
    print(f"Gradient:      {result.gradient_norm:.3e}")
    print(f"Elapsed:       {elapsed:.2f} s")

    for spin, occ in (("alpha", OCC_ALPHA), ("beta", OCC_BETA)):
        for m, n_occ in occ.items():
            for i in range(n_occ):
                prefix = f"{spin}_m{m}_occ{i + 1}"
                print(
                    f"{prefix}: norm={row[prefix + '_norm']:.8f}, "
                    f"<z>={row[prefix + '_z_mean']:+.3e}, "
                    f"<z2>={row[prefix + '_z2_mean']:.8f}, "
                    f"<rho2>={row[prefix + '_rho2_mean']:.8f}, "
                    f"even_res={row[prefix + '_even_residual']:.3e}, "
                    f"odd_res={row[prefix + '_odd_residual']:.3e}"
                )

    return row


def write_csv(rows: list[dict]) -> None:
    if not rows:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Union of keys, preserving the first-seen order.
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV saved to: {CSV_PATH.resolve()}")


def print_summary(rows: list[dict]) -> None:
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(
        f"{'case':<16} {'N':>5} {'E (Ha)':>19} "
        f"{'error (mHa)':>15} {'|grad|':>12} {'iters':>7} {'time (s)':>10}"
    )
    for r in rows:
        print(
            f"{r['label']:<16} {r['n_intervals']:5d} "
            f"{r['energy']:19.11f} "
            f"{1000.0 * r['energy_error']:15.6f} "
            f"{r['gradient_norm']:12.3e} "
            f"{r['iterations']:7d} "
            f"{r['elapsed_seconds']:10.2f}"
        )

    repeat_rows = [r for r in rows if r["label"].startswith("repeat_80")]
    if len(repeat_rows) == 2:
        delta = repeat_rows[1]["energy"] - repeat_rows[0]["energy"]
        print(f"\n80x80 repeatability |Delta E| = {abs(delta):.3e} Ha")

    print("\nInterpretation:")
    print("- Repeatability: compare repeat_80_a and repeat_80_b.")
    print("- Grid dependence: compare 80, 100, 120 and 160 at fixed A,b,t_max.")
    print("- State identity: compare occupied-orbital moments and parity residuals.")
    print("- Do not interpret a non-converged SCF energy as a grid-convergence point.")


def main() -> None:
    print("Be+ FEM-UHF controlled grid/state diagnostic benchmark")
    print(f"Reference energy: {REFERENCE_ENERGY:.12f} Ha")
    print(
        f"Z={Z}, N_alpha={N_ALPHA}, N_beta={N_BETA}, B={B_FIELD}, "
        f"m={M_VALUES.tolist()}"
    )
    print(
        f"A_rho={A_RHO}, A_z={A_Z}, b={MAP_B}, t_max={T_MAX}, "
        f"quadrature={QUADRATURE_ORDER}"
    )
    print(f"parity_by_m={{0: 'even'}}; gradient tolerance={GRADIENT_TOLERANCE:g}")

    rows = []
    for label, n in RUNS:
        row = run_case(label, n)
        rows.append(row)
        write_csv(rows)

    print_summary(rows)


if __name__ == "__main__":
    main()
