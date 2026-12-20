"""Reproducible atomic ASCI, optional small-space dense and MOC checks."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from ci.asci import asci
from ci.davidson import davidson
from ci.hamiltonian import build_ci_hamiltonian
from ci.sigma.moc import MOC
from ci.space import FCISpace, SCISpace
from grid.mesh import make_atomic_mesh
from integrals.tensor import IntegralEngine
from orbitals.basis import build_orbital_basis
from orbitals.virtuals import add_correlation_virtuals
from scf.system import ElectronicSystem, Configuration
from scf.uhf import run_uhf


# Z, N_alpha, N_beta. All occupied roots are even and m=0.
SYSTEMS = {'he-triplet': (2, 0, 2), 'he': (2, 1, 1),
           'li': (3, 1, 2), 'be-plus': (4, 1, 2), 'be': (4, 2, 2)}
# Single-frequency FEM eigenvectors per (|m|, even/odd z parity).
# Include both signs of m. The two small profiles are for FCI checks.
PROFILES = {
    'small': ((3, 3), (2, 2)),
    'confined': ((3, 2), (2, 0)),
    'fem122': ((22, 18), (11, 10), (6, 5), (3, 3), (2, 1)),
    'fem188': ((34, 30), (17, 14), (9, 8), (5, 4), (3, 2)),
    'fem254': ((48, 42), (22, 18), (12, 10), (7, 6), (4, 3)),
}


def virtual_counts(profile):
    rows = PROFILES[profile]
    return {(m, parity): rows[abs(m)][j]
            for m in range(1-len(rows), len(rows))
            for j, parity in enumerate((1, -1)) if rows[abs(m)][j]}


# Becken et al. (1999), Tables 2 & 4. Al-Hujaj & Schmelcher (2004), Table II.
# Used only to report differences after SCI.
PUBLISHED = {'he-triplet': {0: -2.175220, 1: -2.650655, 2: -2.999708,
                            5: -3.768199, 10: -4.627450, 20: -5.772448},
             'he': {0: -2.903351, 1: -2.729508, 2: -2.329780, 5: -.574877},
             'li': {1: -7.458550}}


def check_fci(result, engine, *, dense_only=False):
    """Compare with dense H and optionally MOC in the same M=0, even-parity sector."""
    return check_fci_many([result], engine, dense_only=dense_only)[0]


def check_fci_many(results, engine, *, dense_only=False):
    """Reuse one dense reference and FCI diagonalization for multiple selections."""
    basis = engine.basis
    space = FCISpace(basis, M=0)
    even = np.array([i for i, d in enumerate(space)
                     if np.prod([basis.orbitals[p].sector.parity
                                 for p in space.occupied(*d)]) == 1])
    sector = SCISpace(basis, M=0, determinants=(space.determinant(i) for i in even))
    H = build_ci_hamiltonian(sector, engine)
    E = np.linalg.eigvalsh(H)[0]
    errors = {}
    if not dense_only:
        moc = MOC(space, engine)

        def even_action(x):
            full = np.zeros(space.n_determinants)
            full[even] = x
            return moc(full)[even]

        root = davidson(even_action, moc.diagonal()[even], tol=1e-10)
        if not root.converged:
            raise RuntimeError('MOC Davidson did not converge')
        errors['moc_minus_dense'] = float(root.energies[0] - E)
    return [_check_selected(r, sector, H, E, space.n_determinants, errors.copy())
            for r in results]


def _check_selected(result, sector, H, E, n_fci, errors):
    if result.space.basis is not sector.basis:
        raise ValueError('FCI and SCI must use the same orbital basis')
    V = np.array([sector.index(*d) for d in result.space])
    Q = np.setdiff1d(np.arange(len(H)), V)
    Hv = H[np.ix_(V, V)]
    v = H[np.ix_(Q, V)] @ result.coefficients
    nz = v != 0
    e2 = np.sum(v[nz]**2 / (result.energy - H.diagonal()[Q[nz]]))
    errors['selected_minus_dense_block'] = float(result.energy - np.linalg.eigvalsh(Hv)[0])
    errors['pt2_minus_dense_formula'] = float(result.pt2.energy_pt2 - e2)
    if max(map(abs, errors.values())) > 1e-9:
        raise RuntimeError(f'FCI validation failed: {errors}')
    return dict(n_fci_even=len(H), n_fci_M0=n_fci, energy_fci=float(E),
                var_minus_fci=float(result.energy-E),
                total_minus_fci=float(result.pt2.energy_total-E), **errors)


def run(atom, field, grid, profile, target, core, *, method='asci', buckets=1,
        omega=1., verify=False, verify_dense=False, cache_mib=1280, verbose=False, sigma='selected'):
    """Run a single even M=0 sector. Energies include spin Zeeman, in Ha."""
    if verify and profile not in ('small', 'confined'):
        raise ValueError('use --verify only with small or confined')
    if verify_dense and (atom != 'he-triplet' or profile not in ('fem122', 'fem188')):
        raise ValueError('large dense comparison configured for he-triplet fem122 or fem188 only')
    z, na, nb = SYSTEMS[atom]
    system = ElectronicSystem(z, na, nb, field)
    config = Configuration(alpha=[(0, 1, i) for i in range(na)],
                           beta=[(0, 1, i) for i in range(nb)])
    start = perf_counter()
    mesh = make_atomic_mesh(grid, grid, A_rho=1.5, A_z=3., b=.12)
    hf = run_uhf(system, mesh, configuration=config, max_iterations=150)
    if not hf.converged:
        raise RuntimeError('UHF failed to converge')
    built = perf_counter()
    counts = virtual_counts(profile)
    add_correlation_virtuals(hf, counts if na else {}, counts if nb else {}, omega=omega)
    basis = build_orbital_basis(hf)
    if not basis.check_orthonormality(1e-8):
        raise RuntimeError('FEM orbitals failed orthonormality check')
    ready = perf_counter()
    if cache_mib < 0:
        raise ValueError('negative potential cache')
    engine = IntegralEngine(basis, cache_size=(cache_mib * 1024**2)//(8*mesh.size))
    s = SCISpace(basis, M=0, determinants=[])
    seed = s.with_determinants([s.reference])
    result = asci(seed, engine, target_dets=target, core_dets=core, method=method,
                  buckets=buckets, verbose=verbose, sigma=sigma)
    elapsed = perf_counter()-start
    ref = PUBLISHED.get(atom, {}).get(field)
    report = dict(atom=atom, sigma=sigma, system=asdict(system), configuration=asdict(config),
                  M=0, z_parity=1, grid=grid, A_rho=1.5, A_z=3., b=.12, order=4,
                  profile=profile, counts=list(counts.items()),
                  omega=omega, virtuals_per_active_spin=sum(counts.values()),
                  spin_orbitals=basis.n_orbitals, target=target, core=core, method=method,
                  buckets=buckets, cache_mib=cache_mib, davidson_tol=1e-9,
                  uhf=float(hf.energy), n_selected=len(result.coefficients),
                  energy_var=result.energy, pt2=asdict(result.pt2),
                  stop_reason=result.stop_reason, published=ref,
                  total_minus_published=None if ref is None else result.pt2.energy_total-ref,
                  history=[asdict(step) for step in result.history],
                  uhf_seconds=built-start, basis_seconds=ready-built,
                  pt2_seconds=result.pt2_seconds, elapsed_seconds=elapsed,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  potential_cache=engine._potential.cache_info()._asdict())
    if platform.system() == 'Linux':
        import resource
        report['peak_process_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if verify or verify_dense:
        report['validation'] = check_fci(result, engine, dense_only=verify_dense)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atom', choices=SYSTEMS, default='he-triplet')
    parser.add_argument('--field', type=float, default=1.)
    parser.add_argument('--grid', type=int, default=64)
    parser.add_argument('--profile', choices=PROFILES, default='fem188')
    parser.add_argument('--target', type=int, default=180)
    parser.add_argument('--core', type=int, default=32)
    parser.add_argument('--sigma', choices=['selected', 'moc', 'hz'], default='selected')
    parser.add_argument('--method', choices=['asci', 'nested'], default='asci')
    parser.add_argument('--buckets', type=int, default=1)
    parser.add_argument('--omega', type=float, default=1.)
    parser.add_argument('--cache-mib', type=int, default=1280)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--verify', action='store_true')
    checks.add_argument('--verify-dense', action='store_true')
    parser.add_argument('--output', type=Path)
    args = vars(parser.parse_args())
    output = args.pop('output')
    report = run(**args, verbose=True)
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data)
    if output:
        output.write_text(data + '\n', encoding='utf-8')
    if report['stop_reason'] not in ('stationary', 'target'):
        raise SystemExit('Selection did not stabilize. Inspect history and adjust core/target.')


if __name__ == '__main__':
    main()
