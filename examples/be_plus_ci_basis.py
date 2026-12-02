"""Be+ UHF -> canonical basis -> h and g for a later CI solver."""
from grid.mesh import make_atomic_mesh
from integrals.tensor import IntegralEngine
from orbitals.basis import build_orbital_basis
from orbitals.evaluate import save_orbitals
from scf.system import ElectronicSystem
from scf.uhf import run_uhf


def main():
    system = ElectronicSystem(Z=4, B=1.0, n_alpha=1, n_beta=2)
    mesh = make_atomic_mesh(80, 80)
    result = run_uhf(
        system, mesh, [0, -1],
        occupations_alpha={0: 1},
        occupations_beta={0: 1, -1: 1},
        parity_by_m={0: 'even', -1: 'even'},
        n_orbitals_alpha=3,
        n_orbitals_beta=4,
        virtual_sectors=[(0, 1), (-1, 1), (0, -1)],
    )
    basis = build_orbital_basis(result)
    integrals = IntegralEngine(basis)
    determinant_energy = integrals.determinant_energy()
    print(f'UHF: {result.energy:.15f} Ha')
    print(f'Determinant from h,g: {determinant_energy:.15f} Ha')
    print(f'Energy difference: {abs(result.energy - determinant_energy):.3e} Ha')
    print(f'Orthonormal: {basis.check_orthonormality(1e-6)}')
    for orbital in basis.orbitals:
        print(orbital.sector, orbital.root, orbital.energy,
              'occupied' if orbital.occupied else 'virtual')
    integrals.export('be_plus_ci.npz')
    save_orbitals(result, 'be_plus_orbitals.npz')
    if abs(result.energy - determinant_energy) > 1e-8:
        raise RuntimeError('inconsistent integrals')


if __name__ == '__main__':
    main()
