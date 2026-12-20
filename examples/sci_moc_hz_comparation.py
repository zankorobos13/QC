"""Li 1s²2s (M=0, Sz=-1/2, even). One FEM basis, two ASCI + EN-PT2 runs.

Run from the project root: python -m examples.sci_moc_hz_comparation
For an additional dense/FCI check: append --small --verify
"""
import argparse
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.sci_vs_fci import check_fci_many, virtual_counts
from ci.asci import asci
from ci.sigma.hz import HZ
from ci.sigma.selected_moc import SelectedMOC
from ci.space import SCISpace
from grid.mesh import make_atomic_mesh
from integrals.tensor import IntegralEngine
from orbitals.basis import build_orbital_basis
from orbitals.virtuals import add_correlation_virtuals
from scf.system import Configuration, ElectronicSystem
from scf.uhf import run_uhf


# Al-Hujaj & Schmelcher, Phys. Rev. A 70, 033411 (2004), Table II.
# Total energies of the lowest doublet in the even M=0 sector, NOT
# necessarily the global ground state. Only used after both solves.
LITERATURE = {0.: -7.477766, 0.1: -7.517154, 0.5: -7.528055,
              1.: -7.458550, 2.: -7.244919, 5.: -6.136918, 10.: -3.406556}


def main(field=1., grid_size=40, omega=4., core=20, target=80,
         small=False, verify=False):
    system = ElectronicSystem(3, 1, 2, B=field)
    config = Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0), (0, 1, 1)])
    grid = make_atomic_mesh(grid_size, grid_size)
    hf = run_uhf(system, grid, configuration=config)
    if not hf.converged:
        raise RuntimeError('UHF did not converge')
    profile = [
            (100, 90),  # |m| = 0
            (56, 48),   # |m| = 1
            (35, 30),   # |m| = 2
            (22, 20),   # |m| = 3
            (15, 12),   # |m| = 4
            (10, 9),    # |m| = 5
            (14, 10),     # |m| = 6
            (8, 6),     # |m| = 7
            (6, 4),     # |m| = 8
        ] # even, odd per |m| and spin
    counts = virtual_counts('confined') if small else {
        (m, parity): profile[abs(m)][j]
        for m in range(-2, 3) for j, parity in enumerate((1, -1))
    }
    add_correlation_virtuals(hf, counts, omega=omega)
    basis = build_orbital_basis(hf)
    if not basis.check_orthonormality(1e-8):
        raise RuntimeError('Non-orthonormal orbital basis')
    space = SCISpace(basis, M=0, determinants=[])
    seed = space.with_determinants([space.reference])
    print(f'Li 1s²2s   B={field:g}   M=0   Sz=-1/2   FEM {grid_size}×{grid_size}')
    print(f'UHF {hf.energy:.12f} Ha   virtuals/spin={sum(counts.values())}'
          f'   omega={omega:g}   core={core}   target={target}', flush=True)

    results = {}
    print('sigma    D   external      ASCI (Ha)       EN-PT2 (Ha)     ASCI+PT2 (Ha)   time (s)')
    for name in ('moc', 'hz'):
        # Same basis and seed, independent caches and determinant selection.
        start = perf_counter()
        result = asci(seed, IntegralEngine(basis, cache_size=2048), sigma=name,
                      core_dets=core, target_dets=target)
        elapsed = perf_counter() - start
        if not result.converged:
            raise RuntimeError(f'{name}: {result.stop_reason}')
        results[name] = result
        print(f'{name.upper():4} {len(result.coefficients):5} {result.pt2.n_external:8}'
              f'  {result.energy:16.12f} {result.pt2.energy_pt2:+16.12f}'
              f' {result.pt2.energy_total:17.12f} {elapsed:9.3f}', flush=True)

    moc, hz = results.values()
    same = set(moc.space) == set(hz.space)
    print(f'Same determinants: {same}')
    differences = (hz.energy - moc.energy, hz.pt2.energy_pt2 - moc.pt2.energy_pt2,
                   hz.pt2.energy_total - moc.pt2.energy_total)
    print('HZ - MOC (Ha): ' + '   '.join(f'{key}={x:+.3e}' for key, x in
          zip(('ASCI', 'PT2', 'total'), differences)))
    print('Al-Hujaj & Schmelcher, Table II, DOI 10.1103/PhysRevA.70.033411')
    ref = LITERATURE.get(field)
    if ref is None:
        print('No tabulated energy in this example for this B.')
    else:
        print(f'Literature {ref:.6f} Ha')
        for key, r in results.items():
            print(f'{key.upper()} - literature (Ha): ASCI={r.energy-ref:+.9f}'
                  f'   ASCI+PT2={r.pt2.energy_total-ref:+.9f}')

    # Independent action on the same vector, even if a tie changed selection.
    x = np.random.default_rng(42).standard_normal(moc.space.n_determinants)
    x /= np.linalg.norm(x)
    vectors = []
    for op_type in (SelectedMOC, HZ):
        engine = IntegralEngine(basis, cache_size=2048)
        start = perf_counter()
        op = op_type(moc.space, engine)
        vectors.append(op(x))
        cold = perf_counter() - start
        times = []
        for _ in range(11):
            start = perf_counter()
            op(x)
            times.append(perf_counter() - start)
        print(f'{op_type.__name__}: setup + first HC {cold:.4f} s, '
              f'warm HC median {median(times)*1e6:.1f} us, cache {op.cached_bytes} B')
    diff = np.linalg.norm(vectors[0] - vectors[1])
    print(f'||(MOC - HZ) x|| on MOC selection = {diff:.3e} Ha')
    if not np.isfinite(diff) or diff > 1e-9:
        raise RuntimeError('Mismatch in the sigma vector on a common space')
    if verify:
        print('Checking both selections against the same dense FCI and FCI-MOC...', flush=True)
        checks = check_fci_many(results.values(), IntegralEngine(basis, cache_size=2048))
        print(f"FCI M=0: {checks[0]['n_fci_M0']}, even: {checks[0]['n_fci_even']}, "
              f"FCI-MOC - dense: {checks[0]['moc_minus_dense']:+.2e} Ha")
        for name, check in zip(results, checks):
            print(f"{name.upper()}   FCI={check['energy_fci']:.12f} Ha"
                  f"   ASCI+PT2 - FCI={check['total_minus_fci']:+.9f} Ha"
                  f"   ASCI - dense(V)={check['selected_minus_dense_block']:+.2e} Ha"
                  f"   PT2 - dense(Q,V)={check['pt2_minus_dense_formula']:+.2e} Ha")
    if not same:
        print('Different selections: inspect ties at the core and target cutoffs.')
    elif max(map(abs, differences)) > 1e-9:
        raise RuntimeError('Different energies on identical selections')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field', type=float, default=1.)
    parser.add_argument('--grid-size', type=int, default=40)
    parser.add_argument('--omega', type=float, default=4.)
    parser.add_argument('--core', type=int, default=20)
    parser.add_argument('--target', type=int, default=80)
    parser.add_argument('--small', action='store_true', help='9 virtual orbitals per spin')
    parser.add_argument('--verify', action='store_true', help='also build full FCI for verification (slower)')
    main(**vars(parser.parse_args()))
