import argparse
import time
import heapq

from ci.space import FCISpace
from integrals.tensor import IntegralEngine

from grid.mesh import make_atomic_mesh

from scf.system import ElectronicSystem, Configuration
from scf.uhf import run_uhf

from orbitals.solver import add_virtuals
from orbitals.basis import build_orbital_basis


def main(M: int | None = None):

    # =========================================================
    # Electronic system
    # =========================================================

    system = ElectronicSystem(
        Z=4,
        B=0.0,
        n_alpha=1,
        n_beta=2,
    )

    configuration = Configuration(
        alpha=[
            (0, 1, 0),  # 1s
        ],
        beta=[
            (0, 1, 0),  # 1s
            (0, 1, 1),  # 2s
        ],
    )

    # =========================================================
    # Grid
    # =========================================================

    mesh = make_atomic_mesh(
        n_rho=80,
        n_z=80,
        A_rho=1.0,
        A_z=1.0,
        b=0.3,

        order=4,
        method="fem",
        # method="fdm"
    )

    # =========================================================
    # UHF
    # =========================================================

    print("\n" + "=" * 60)
    print("UHF CALCULATION")
    print("=" * 60)

    start = time.perf_counter()

    result = run_uhf(
        system=system,
        grid=mesh,
        configuration=configuration,

        max_iterations=150,
        energy_tolerance=1e-10,
        residual_tolerance=2e-7,

        verbose=True,
    )

    uhf_time = time.perf_counter() - start

    print(f"\nTotal energy: {result.energy:.12f} Ha")
    print(f"Converged:    {result.converged}")
    print(f"Iterations:   {result.iterations}")
    print(f"UHF time:     {uhf_time:.3f} s")

    if not result.converged:
        raise RuntimeError("UHF did not converge")

    # =========================================================
    # Virtual orbitals
    # =========================================================

    print("\n" + "=" * 60)
    print("VIRTUAL ORBITALS")
    print("=" * 60)

    n_orbitals_alpha = 10
    n_orbitals_beta = 10

    # Select lowest-energy virtuals across the candidate sectors.
    virtual_sectors = [
        (m, parity) for m in range(-2, 3) for parity in (1, -1)
    ]

    print(f"Alpha orbitals: {n_orbitals_alpha}")
    print(f"Beta orbitals:  {n_orbitals_beta}")
    print(f"Sectors:        {virtual_sectors}")
    print("Calculating virtual orbitals...", flush=True)

    start = time.perf_counter()

    add_virtuals(
        result,
        n_alpha=n_orbitals_alpha,
        n_beta=n_orbitals_beta,
        sectors=virtual_sectors,
        tol=1e-6,
    )

    virtual_time = time.perf_counter() - start

    print(f"Virtual orbitals time: {virtual_time:.3f} s")

    # =========================================================
    # Orbital basis
    # =========================================================

    basis = build_orbital_basis(result)

    print("\n" + "=" * 60)
    print("ORBITAL BASIS")
    print("=" * 60)

    print("\nAlpha orbital energies:")
    print(result.orbital_energies_alpha)

    print("\nBeta orbital energies:")
    print(result.orbital_energies_beta)

    # =========================================================
    # FCI diagonal energies (no off-diagonal coupling)
    # =========================================================

    start = time.perf_counter()
    print("\n" + "=" * 90)
    print("FCI DIAGONAL ENERGIES")
    print("=" * 90)
    space = FCISpace(basis, M=M)
    engine = IntegralEngine(basis)
    print(f"Total M:       {space.M if space.M is not None else 'all'}")
    print(f"Alpha strings: {space.alpha.n_strings}")
    print(f"Beta strings:  {space.beta.n_strings}")
    print(f"Determinants:  {space.n_determinants}")
    print(f"Full dimension: {space.n_full_determinants}")
    if space.n_determinants == 0:
        raise ValueError(f"No determinants with M={space.M} in this orbital basis")

    ref_energy = engine.determinant_energy(space.occupied(*space.reference))
    ref_m = space.magnetic_number(*space.reference)
    print(f"UHF reference M:      {ref_m}")
    if space.contains(*space.reference):
        print(f"UHF reference address: {space.address(*space.reference)}")
        if M is not None:
            print(f"UHF reference index:   {space.index(*space.reference)}")
    else:
        print(f"UHF reference address: {space.address(*space.reference)} (outside selected CI sector)")
    print(f"UHF reference energy: {ref_energy:.12f} Ha")
    print(f"Reference - UHF:      {ref_energy - result.energy:+.3e} Ha")
    if abs(ref_energy - result.energy) > 1e-7:
        raise RuntimeError("Reference determinant energy disagrees with UHF")

    def diagonal_energies():
        for i, (alpha, beta) in enumerate(space.iter_determinants()):
            energy = engine.determinant_energy(space.occupied(alpha, beta))
            yield energy, i, alpha, beta

    # Evaluate every determinant; retain only the ten lowest energies.
    best = heapq.nsmallest(10, diagonal_energies())
    index_header = f"{'Index':>8} " if M is not None else ""
    print(f"\n{'Rank':>4} {index_header}{'Address':>8} {'Alpha':>12} {'Beta':>12} "
          f"{'M':>4} {'Energy (Ha)':>18} {'Delta UHF (Ha)':>18}")
    for rank, (energy, i, alpha, beta) in enumerate(best, 1):
        a = format(alpha, f"0{space.n_orbitals_alpha}b")[::-1]
        b = format(beta, f"0{space.n_orbitals_beta}b")[::-1]
        address = space.address(alpha, beta)
        m = space.magnetic_number(alpha, beta)
        index_column = f"{i:8d} " if M is not None else ""
        print(f"{rank:4d} {index_column}{address:8d} {a:>12} {b:>12} "
              f"{m:4d} {energy:18.12f} {energy-result.energy:+18.12f}")
    print("\nBit strings: first orbital on the left (PDF convention).")
    print("Diagonal energies only; not FCI eigenvalues.")
    diagonal_time = time.perf_counter() - start

    # =========================================================
    # Summary
    # =========================================================

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print(f"Total energy:          {result.energy:.12f} Ha")
    print(f"UHF time:              {uhf_time:.3f} s")
    print(f"Virtual orbitals time: {virtual_time:.3f} s")
    print(f"CI diagonal time:      {diagonal_time:.3f} s")
    print(f"Total elapsed time:    {uhf_time + virtual_time + diagonal_time:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CI diagonal energies of Be+")
    parser.add_argument("--M", "--m", type=int, default=None,
                        help="Fixed total orbital magnetic quantum number (default: all)")
    main(M=parser.parse_args().M)
