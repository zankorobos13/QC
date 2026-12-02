"""Reconstruct physical orbital amplitudes from weighted FD vectors."""
import numpy as np


def evaluate_orbital_grid(grid, orbital, *, full_z=False):
    """Return u(rho,z), using the exact z reflection parity if requested.

    The midpoint grid excludes z=0. The azimuthal factor exp(i*m*phi)/sqrt(2*pi)
    is not included. Output shape is (n_rho, n_z) or (n_rho, 2*n_z).
    """
    u = grid.physical(orbital.q).reshape(grid.shape)
    if full_z:
        u = np.concatenate((orbital.sector.parity * u[:, ::-1], u), axis=1)
    return u


def save_orbitals(result, path):
    """Store q, physical amplitudes on z>0, weights, sectors and field in NPZ."""
    orbitals = result.orbitals
    grid = result.grid
    np.savez_compressed(
        path,
        q=np.stack([o.q for o in orbitals]),
        u=np.stack([evaluate_orbital_grid(grid, o) for o in orbitals]),
        rho=grid.r.x,
        z=grid.z.x,
        w=grid.w.reshape(grid.shape),
        m=[o.sector.m for o in orbitals],
        spin=[o.sector.spin for o in orbitals],
        parity=[o.sector.parity for o in orbitals],
        root=[o.root for o in orbitals],
        occupied=[o.occupied for o in orbitals],
        orbital_energies=[o.energy for o in orbitals],
        energy=result.total_energy,
        Z=result.system.Z,
        B=result.system.B,
        n_alpha=result.system.n_alpha,
        n_beta=result.system.n_beta,
        converged=result.converged,
    )
