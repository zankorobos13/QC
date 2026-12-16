"""He 1s². FEM UHF → ASCI + EN-PT2."""
import argparse
from time import perf_counter

from ci.asci import asci
from ci.space import SCISpace
from grid.mesh import make_atomic_mesh
from integrals.tensor import IntegralEngine
from orbitals.basis import build_orbital_basis
from orbitals.virtuals import add_correlation_virtuals
from scf.system import Configuration, ElectronicSystem
from scf.uhf import run_uhf


def main(field=0, grid_size=80, omega=2.0, core=100, target=1000):
    start = perf_counter()
    system = ElectronicSystem(2, 1, 1, B=field)
    config = Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0)])
    grid = make_atomic_mesh(grid_size, grid_size)
    print(f"He 1s²   B={field:g}   M=0   FEM {grid_size}×{grid_size}", flush=True)
    hf = run_uhf(system, grid, configuration=config, max_iterations=150)
    if not hf.converged:
        raise RuntimeError("UHF did not converge")
    print(f"UHF        {hf.energy:.12f} Ha", flush=True)

    # Virtual counts per spin by |m| and z parity (even, odd).
    profile = [
        (34, 30),  # |m| = 0
        (17, 14),  # |m| = 1
        (9, 8),    # |m| = 2
        (5, 4),    # |m| = 3
        (3, 2),    # |m| = 4
    ]

    m_max = len(profile) - 1

    counts = {
        (m, p): profile[abs(m)][j]
        for m in range(-m_max, m_max + 1)
        for j, p in enumerate((1, -1))
    }
    add_correlation_virtuals(hf, counts, omega=omega)
    basis = build_orbital_basis(hf)
    engine = IntegralEngine(basis, cache_size=16384)
    space = SCISpace(basis, M=0, determinants=[])
    seed = space.with_determinants([space.reference])
    result = asci(seed, engine, core_dets=core, target_dets=target, verbose=True)
    if not result.converged:
        raise RuntimeError(f"ASCI did not converge: {result.stop_reason}")

    print(f"ASCI       {result.energy:.12f} Ha")
    print(f"EN-PT2     {result.pt2.energy_pt2:+.12f} Ha")
    print(f"ASCI+PT2   {result.pt2.energy_total:.12f} Ha")
    print(f"External   {result.pt2.n_external}    Time {perf_counter()-start:.1f} s")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", type=float, default=0)
    parser.add_argument("--grid-size", type=int, default=80)
    parser.add_argument("--omega", type=float, default=2.0)
    parser.add_argument("--core", type=int, default=100)
    parser.add_argument("--target", type=int, default=1000)
    main(**vars(parser.parse_args()))
