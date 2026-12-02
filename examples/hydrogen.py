"""Hydrogen one-electron spectra in two magnetic sectors."""
from grid.mesh import make_atomic_mesh
from orbitals.solver import solve_orbitals


def main():
    grid = make_atomic_mesh(80, 80, A_rho=4.0, A_z=4.0)
    orbital_sets = solve_orbitals(grid, Z=1, B=0.0, m=[0, -1], n_orbitals=[2, 1])
    for orbital_set in orbital_sets:
        print('m:', orbital_set.m)
        print('E:', orbital_set.energies)
        print('Residuals:', orbital_set.residual_norms)
        print('Orthonormality error:', orbital_set.orthonormality_error())


if __name__ == '__main__':
    main()
