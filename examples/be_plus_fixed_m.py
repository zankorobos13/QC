"""One SCF calculation for Be+ 1s^2 2s on the 80x80 mesh."""
from grid.mesh import make_atomic_mesh
from scf.system import ElectronicSystem
from scf.uhf import run_uhf


def main():
    system = ElectronicSystem(Z=4, B=0.0, n_alpha=1, n_beta=2)
    result = run_uhf(
        system=system,
        grid=make_atomic_mesh(80, 80),
        m_values=[0],
        parity_by_m={0: 'even'},
    )
    print(f'E = {result.energy:.12f} Ha')
    print(f'Converged: {result.converged}; iterations: {result.iterations}')
    print(f'Residual: {result.residual_norm:.3e}')
    print(result.configuration)
    assert result.converged
    assert abs(result.energy - (-14.277587030736079)) < 1e-9


if __name__ == '__main__':
    main()
