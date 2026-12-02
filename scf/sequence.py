"""Grid refinement with parity-aware interpolation of occupied orbitals."""
from dataclasses import replace
import numpy as np
from scipy.interpolate import RectBivariateSpline
from grid.mesh import Grid, GridSettings
from scf.uhf import run_uhf, SCFSettings
from grid.extrapolation import richardson

def interpolate_occupied(result, target):
    """Interpolate physical amplitudes, then map to weighted grid coordinates."""
    g = result.grid
    r = g.r.x
    z = g.z.x
    out = {}
    for o in result.occupied:
        u = g.physical(o.q).reshape(g.shape)
        rp = (-1) ** abs(o.sector.m)
        zp = o.sector.parity
        # Mirror two nodes on each symmetry boundary; add a zero outer face.
        rr = np.r_[-r[1::-1], r, g.r.faces[-1]]
        zz = np.r_[-z[1::-1], z, g.z.faces[-1]]
        ext = np.vstack((rp * u[1::-1], u, np.zeros((1, len(z)))))
        ext = np.column_stack((zp * ext[:, 1::-1], ext, np.zeros(len(rr))))
        fn = RectBivariateSpline(rr, zz, ext, kx=3, ky=3, s=0)
        v = fn(target.r.x, target.z.x)
        v[target.r.x > r[-1], :] = 0
        v[:, target.z.x > z[-1]] = 0
        out.setdefault(o.sector, []).append(v.ravel() * np.sqrt(2 * target.w))
    return {s: np.column_stack(v) for s, v in out.items()}

def run_sequence(system, configuration, sizes=(40, 60, 80), grid=GridSettings(), settings=SCFSettings(), powers=(0, 2, 3)):
    sizes = tuple(sizes)
    if tuple(sorted(set(sizes))) != sizes:
        raise ValueError('sizes must increase')
    results = []
    # Resolve shorthand once; extrapolate the same state on every grid.
    resolved = configuration
    for n in sizes:
        target = Grid(replace(grid, n_rho=n, n_z=n))
        initial = interpolate_occupied(results[-1], target) if results else None
        r = run_uhf(system, configuration=resolved, grid=target, settings=settings, initial=initial)
        if not r.converged:
            raise RuntimeError(f'SCF failed at {n}x{n}')
        results.append(r)
        resolved = r.configuration
    return (results, richardson(sizes, [r.total_energy for r in results], powers))
