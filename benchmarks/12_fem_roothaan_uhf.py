"""Conventional Roothaan UHF-SCF in a truncated FEM orbital basis.

Run from the QC project root:
    python benchmarks/12_fem_roothaan_uhf.py
"""
import time
import numpy as np

from grid.mesh import make_atomic_mesh
from scf.system import ElectronicSystem
from scf.fem_scf import run_uhf_fem_scf


# Be+ 1s^2 2s, B=0, even z parity.
SYSTEM = ElectronicSystem(Z=4.0, n_alpha=1, n_beta=2, B=0.0)
M_VALUES = np.array([0], dtype=int)
N_ORBITALS_BY_M = {0: 12}
OCC_ALPHA = {0: 1}
OCC_BETA = {0: 2}
PARITY_BY_M = {0: "even"}

# Stable baseline mesh. To reproduce the alternative mesh from the
# recent test, change to A_RHO=A_Z=2.0, MAP_B=0.01, T_MAX=0.999,
# QUADRATURE_ORDER=12. That extreme box is substantially more expensive.
N_RHO = 80
N_Z = 80
A_RHO = 1.0
A_Z = 1.0
MAP_B = 0.5
T_MAX = 0.98
QUADRATURE_ORDER = 8


def main():
    rho_mesh, z_mesh = make_atomic_mesh(
        n_rho=N_RHO,
        n_z=N_Z,
        A_rho=A_RHO,
        A_z=A_Z,
        b=MAP_B,
        t_rho_max=T_MAX,
        t_z_max=T_MAX,
    )
    rho, z = rho_mesh.physical, z_mesh.physical

    print(f"rho_max={rho[-1]:.8f} a0, z=[{z[0]:.8f}, {z[-1]:.8f}] a0")
    print(f"dr(0)={rho[1]-rho[0]:.6e}, dz(0)={z[np.searchsorted(z, 0.0)+1]-z[np.searchsorted(z, 0.0)]:.6e}")

    start = time.perf_counter()
    result = run_uhf_fem_scf(
        system=SYSTEM,
        rho_nodes=rho,
        z_nodes=z,
        m_values=M_VALUES,
        n_orbitals_by_m=N_ORBITALS_BY_M,
        occupations_alpha=OCC_ALPHA,
        occupations_beta=OCC_BETA,
        parity_by_m=PARITY_BY_M,
        quadrature_order=QUADRATURE_ORDER,
        max_iterations=150,
        energy_tolerance=1e-10,
        density_tolerance=1e-8,
        commutator_tolerance=1e-7,
        diis_size=8,
        damping=0.0,
        verbose=True,
    )
    elapsed = time.perf_counter() - start

    print("\n" + "=" * 72)
    print("FEM ORBITAL-BASIS Roothaan UHF-SCF")
    print("=" * 72)
    print(f"Energy:          {result.energy:.12f} Ha")
    print(f"Converged:       {result.converged}")
    print(f"Iterations:      {result.iterations}")
    print(f"Density error:   {result.density_error:.3e}")
    print(f"Commutator norm: {result.commutator_norm:.3e}")
    print(f"Elapsed:         {elapsed:.2f} s")
    print("FEM orbital norms (C^dagger S C diagonal):")
    for spin, values in (("alpha", result.orbital_norms_alpha),
                         ("beta", result.orbital_norms_beta)):
        for m, norms in values.items():
            print(f"  {spin}, m={m}: {np.array2string(norms, precision=12)}")


if __name__ == "__main__":
    main()
