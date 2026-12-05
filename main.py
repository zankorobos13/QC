import time

from grid.mesh import make_atomic_mesh

from scf.system import ElectronicSystem, Configuration
from scf.uhf import run_uhf

from orbitals.solver import add_virtuals
from orbitals.basis import build_orbital_basis


def main():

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

    virtual_sectors = [
        (0, 1),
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
    # Summary
    # =========================================================

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print(f"Total energy:          {result.energy:.12f} Ha")
    print(f"UHF time:              {uhf_time:.3f} s")
    print(f"Virtual orbitals time: {virtual_time:.3f} s")
    print(f"Total elapsed time:    {uhf_time + virtual_time:.3f} s")


if __name__ == "__main__":
    main()