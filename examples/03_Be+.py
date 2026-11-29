"""Be+ UHF directly in the FEM basis (no MO Coulomb tensor)."""

import time
import numpy as np

from grid.mesh import make_atomic_mesh
from scf.system import ElectronicSystem
from scf.fem_uhf import run_uhf_fem


def main():
    system = ElectronicSystem(
        Z=4.0,
        n_alpha=1,
        n_beta=2,
        B=0.0,
    )

    rho_mesh, z_mesh = make_atomic_mesh(
        n_rho=240,
        n_z=240,
        A_rho=1.0,
        A_z=1.0,
        b=0.5,
        t_rho_max=0.99,
        t_z_max=0.99,
    )

    rho_nodes = rho_mesh.physical
    z_nodes = z_mesh.physical

    start = time.perf_counter()
    result = run_uhf_fem(
        system=system,
        rho_nodes=rho_nodes,
        z_nodes=z_nodes,
        m_values=np.array([0], dtype=int),
        # Fixed 1s^2 2s-like symmetry sector for this B=0 example.
        occupations_alpha={0: 1},
        occupations_beta={0: 2},
        # In the m=0 sector, 2s and 2p_z are nearly degenerate.
        # The Be+ 1s^2 2s state has even z parity.
        parity_by_m={0: "even"},
        n_orbitals_alpha=12,
        n_orbitals_beta=12,
        quadrature_order=8,
        max_iterations=250,
        energy_tolerance=1e-10,
        gradient_tolerance=1e-6,
        initial_step=1.0,
        verbose=True,
    )

    print("\nFEM-UHF results")
    print(f"Converged:      {result.converged}")
    print(f"Iterations:     {result.iterations}")
    print(f"Energy:         {result.energy:.12f} Ha")
    print(f"Gradient norm:  {result.gradient_norm:.3e}")
    print(f"Elapsed:        {time.perf_counter() - start:.2f} s")
    print("Alpha occupations:", result.occupations_alpha)
    print("Beta occupations: ", result.occupations_beta)
    print("Alpha orbital counts:", result.orbital_counts_alpha)
    print("Beta orbital counts: ", result.orbital_counts_beta)
    print("Alpha orbital energies:", result.orbital_energies_alpha)
    print("Beta orbital energies: ", result.orbital_energies_beta)


if __name__ == "__main__":
    main()
