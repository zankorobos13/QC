"""Electron density from orthonormal weighted-grid occupied orbitals."""


def build_density(grid, occupied):
    """Axial density sum |u_i|², without the 1/(2*pi) azimuthal factor."""
    return sum((C * C).sum(axis=1) for C in occupied.values()) / (2 * grid.w)
