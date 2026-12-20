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


def main(field=0, grid_size=44, omega=3.4124, core=6, target=20):
    start = perf_counter()
    system = ElectronicSystem(3, 1, 2, B=field)
    config = Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0), (0, 1, 1)])
    grid = make_atomic_mesh(grid_size, grid_size)
    print(f"Li 1s2 2s1   B={field:g}   M=0   FEM {grid_size}×{grid_size}", flush=True)
    hf = run_uhf(system, grid, configuration=config, max_iterations=150)
    if not hf.converged:
        raise RuntimeError("UHF did not converge")
    print(f"UHF        {hf.energy:.12f} Ha", flush=True)

    # Virtual counts per spin by |m| and z parity (even, odd).
    profile = [
        (45, 36,  5.0),  # |m| = 0
        (27, 23,  5.0),  # |m| = 1
        (18, 15, 12.0),  # |m| = 2
        (12,  9, 18.0),  # |m| = 3
        (8,   6, 22.0),  # |m| = 4
        (5,   3, 25.0),  # |m| = 5
        (3,   2, 28.0),  # |m| = 6
    ]

    add_correlation_virtuals(hf, profile=profile)
    
    basis = build_orbital_basis(hf)
    engine = IntegralEngine(basis, cache_size=16384)
    space = SCISpace(basis, M=0, determinants=[])
    seed = space.with_determinants([space.reference])
    result = asci(seed, engine, core_dets=core, target_dets=target, verbose=True, sigma="hz")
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
    parser.add_argument("--grid-size", type=int, default=44)
    parser.add_argument("--omega", type=float, default=3.4124)
    parser.add_argument("--core", type=int, default=6)
    parser.add_argument("--target", type=int, default=20)
    main(**vars(parser.parse_args()))
