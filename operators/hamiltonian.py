"""One-electron atomic Hamiltonian in a homogeneous axial magnetic field."""
from scipy import sparse as sp


def build_hamiltonian(grid, Z, B, m, spin, parity=1):
    """Kinetic + nuclear attraction + orbital/spin Zeeman + diamagnetic.

    Convention: exp(+i*m*phi); spin = +1 (alpha) or -1 (beta).
    All quantities are in atomic units.
    """
    if grid.settings.method == 'fem':
        from operators.fem import nuclear_matrix
        potential = B * (m / 2 + spin / 2) + B * B * grid.rho ** 2 / 8
        return grid.laplacian(m, parity) * 0.5 - Z*nuclear_matrix(grid, m, parity) + sp.diags(potential, format='csc')
    potential = -Z / grid.radius + B * (m / 2 + spin / 2) + B * B * grid.rho ** 2 / 8
    return grid.laplacian(m, parity) * 0.5 + sp.diags(potential, format='csc')
