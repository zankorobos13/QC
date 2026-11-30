"""Be+ UHF-SCF directly in the complete Q1 FEM basis (matrix-free Fock)."""
from __future__ import annotations

import time
import numpy as np

from grid.mesh import make_atomic_mesh
from scf.system import ElectronicSystem
from scf.fem_full_uhf import run_uhf_fem_full


def main():
    system = ElectronicSystem(Z=2.0, n_alpha=1, n_beta=1, B=0.0)

    # Exact mesh configuration from the user's latest Be+ test.  This is a
    # very large box with a strongly graded mesh; the full-space SCF can be
    # substantially more expensive than the 12-orbital truncated solver.
    rho_mesh, z_mesh = make_atomic_mesh(
        n_rho=80,
        n_z=80,
        A_rho=2.0,
        A_z=2.0,
        b=0.01,
        t_rho_max=0.999,
        t_z_max=0.999,
    )
    rho_nodes = rho_mesh.physical
    z_nodes = z_mesh.physical

    print(f"rho_max={rho_nodes[-1]:.8f} a0, z=[{z_nodes[0]:.8f}, {z_nodes[-1]:.8f}] a0")
    print(f"dr(0)={rho_nodes[1]-rho_nodes[0]:.6e}, dz(0)={z_nodes[1]-z_nodes[0]:.6e}")

    start = time.perf_counter()
    result = run_uhf_fem_full(
        system=system,
        rho_nodes=rho_nodes,
        z_nodes=z_nodes,
        m_values=np.array([0], dtype=int),
        occupations_alpha={0: 1},
        occupations_beta={0: 1},
        parity_by_m={0: "even"},
        quadrature_order=12,
        max_iterations=100,
        energy_tolerance=1e-8,
        density_tolerance=1e-6,
        residual_tolerance=1e-5,
        eigensolver_tolerance=1e-6,
        eigensolver_maxiter=100,
        damping=0.2,
        verbose=True,
    )
    elapsed = time.perf_counter() - start

    print("\n" + "=" * 72)
    print("FULL FEM-BASIS MATRIX-FREE ROOTHAN UHF")
    print("=" * 72)
    print(f"Energy:          {result.energy:.12f} Ha")
    print(f"Converged:       {result.converged}")
    print(f"Iterations:      {result.iterations}")
    print(f"Density error:   {result.density_error:.3e}")
    print(f"Fock residual:   {result.residual_norm:.3e}")
    print(f"FEM dimensions:  {result.fem_dimensions}")
    print(f"Elapsed:         {elapsed:.2f} s")
    print("FEM orbital norms:")
    for spin, values in (("alpha", result.orbital_norms_alpha), ("beta", result.orbital_norms_beta)):
        for m, norms in values.items():
            print(f"  {spin}, m={m}: {norms}")


if __name__ == "__main__":
    main()
