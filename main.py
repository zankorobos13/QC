import argparse
import time
import heapq

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from ci.sigma.moc import MOC
from ci.davidson import davidson
from scipy.sparse.linalg import LinearOperator

from ci.hamiltonian import build_ci_hamiltonian
from ci.slater_condon import SlaterCondon

from ci.space import FCISpace
from integrals.tensor import IntegralEngine

from grid.mesh import make_atomic_mesh

from scf.system import ElectronicSystem, Configuration
from scf.uhf import run_uhf

from orbitals.solver import add_virtuals
from orbitals.virtuals import add_correlation_virtuals
from orbitals.basis import build_orbital_basis


def main(M: int | None = 0, n_roots: int = 1, *,
         virtual_mode: str = "confined", omega: float = 10.0, grid_size: int = 80,
         ci_method: str = "moc", solver: str = "davidson",
         ci_tol: float = 1e-9, max_iterations: int = 200,
         max_subspace: int = 40, moc_cache_mib: int = 64,
         ci_verbose: bool = True):
    if n_roots < 1:
        raise ValueError("n_roots must be positive")
    if solver not in ("davidson", "arpack"):
        raise ValueError("unknown CI eigensolver")
    if not np.isfinite(ci_tol) or ci_tol <= 0:
        raise ValueError("ci_tol must be positive and finite")
    if moc_cache_mib < 0:
        raise ValueError("moc_cache_mib must be nonnegative")
    total_start = time.perf_counter()

    # =========================================================
    # Electronic system
    # =========================================================

    system = ElectronicSystem(
        Z=3,
        B=1.0,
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
        n_rho=grid_size,
        n_z=grid_size,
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

    # Counts of VIRTUAL orbitals, not including the occupied orbitals.
    # Symmetric +/-m pairs; radial and angular coverage are explicit.
    virtual_counts = {
        (0, 1): 12,
        (0, -1): 8,

        (-1, 1): 6,  (1, 1): 6,
        (-1, -1): 4, (1, -1): 4,

        (-2, 1): 3,  (2, 1): 3,
        (-2, -1): 2, (2, -1): 2,

        (-3, 1): 2,  (3, 1): 2,
        (-3, -1): 1, (3, -1): 1,

        (-4, 1): 1,  (4, 1): 1,
        (-4, -1): 1, (4, -1): 1,
    }
    print(f"Virtual mode: {virtual_mode}")
    print("Calculating virtual orbitals...", flush=True)
    start = time.perf_counter()
    if virtual_mode == "confined":
        print(f"Auxiliary omega: {omega:g} a.u.")
        if n_roots > 1:
            print("Note: compact basis is optimized for ground-state correlation; "
                  "excited states require additional diffuse virtuals.")
        print(f"Virtual counts per spin: {virtual_counts}")
        add_correlation_virtuals(result, virtual_counts, omega=omega)
    elif virtual_mode == "canonical":
        # Original global energy selection, retained for comparison.
        add_virtuals(result, n_alpha=20, n_beta=20,
                     sectors=[(m, p) for m in range(-3, 4) for p in (1, -1)],
                     tol=1e-6)
    else:
        raise ValueError("unknown virtual mode")
    print(f"Alpha orbitals: {len(result.orbital_energies_alpha)}")
    print(f"Beta orbitals:  {len(result.orbital_energies_beta)}")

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

    print("\nORBITAL DETAILS (physical Fock energies)")
    print(f"{'Index':>5} {'Spin':>5} {'m':>3} {'Parity':>6} {'Occ':>4} "
          f"{'Energy (Ha)':>16} {'<r> (a0)':>12}")
    for i, o in enumerate(basis.orbitals):
        radius = np.dot(o.q**2, result.grid.radius)
        print(f"{i:5d} {o.sector.spin:5d} {o.sector.m:3d} {o.sector.parity:6d} "
              f"{int(o.occupied):4d} {o.energy:16.8f} {radius:12.6f}")
    overlap_error = np.max(np.abs(basis.overlap() - np.eye(basis.n_orbitals)))
    print(f"Basis orthonormality error: {overlap_error:.3e}")
    if overlap_error > 1e-9:
        raise RuntimeError("Nonorthonormal CI basis")

    # =========================================================
    # FCI operator (MOC or dense reference)
    # =========================================================

    print("\n" + "=" * 90)
    print("FCI HAMILTONIAN")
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

    ref_energy = SlaterCondon(space, engine).diagonal(space.reference)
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

    start = time.perf_counter()
    if ci_method == "moc":
        print("Preparing MOC string intermediates...", flush=True)
        moc = MOC(space, engine, cache_bytes=moc_cache_mib * 1024**2)
        diagonal = moc.diagonal()
        action = moc.aslinearoperator()
        print(f"MOC cache limit:          {moc_cache_mib} MiB")
        print(f"Alpha string Hamiltonian: {moc.H_alpha.shape}, nnz={moc.H_alpha.nnz}")
        print(f"Beta string Hamiltonian:  {moc.H_beta.shape}, nnz={moc.H_beta.nnz}")
        print(f"Mixed pair integrals:     {moc.mixed_integrals.nbytes / 1024**2:.3f} MiB")
        print("Full determinant Hamiltonian: not constructed")
    elif ci_method == "dense":
        print("Building dense CI Hamiltonian...", flush=True)
        H = build_ci_hamiltonian(space, engine)
        if not np.isfinite(H).all():
            raise RuntimeError("Non-finite CI Hamiltonian element")
        diagonal = H.diagonal()
        action = H
        nnz = np.count_nonzero(H)
        print(f"Hamiltonian shape:    {H.shape}")
        print(f"Matrix memory:        {H.nbytes / 1024**2:.3f} MiB")
        print(f"Nonzero elements:     {nnz} ({100 * nnz / H.size:.2f}%)")
    else:
        raise ValueError("unknown CI method")
    build_time = time.perf_counter() - start
    if not np.isfinite(diagonal).all():
        raise RuntimeError("Non-finite CI diagonal")
    ref_index = space.index(*space.reference) if space.contains(*space.reference) else None
    if ref_index is not None and abs(diagonal[ref_index] - result.energy) > 1e-7:
        raise RuntimeError("CI Hamiltonian reference diagonal disagrees with UHF")
    print(f"CI preparation time: {build_time:.3f} s")

    def diagonal_energies():
        for i, (alpha, beta) in enumerate(space.iter_determinants()):
            yield diagonal[i], i, alpha, beta

    print("\nLOWEST DETERMINANT DIAGONAL ENERGIES")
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
    print("Diagonal energies are not FCI eigenvalues.")

    # =========================================================
    # Matrix-free Davidson / ARPACK or dense reference
    # =========================================================

    print("\n" + "=" * 90)
    print("FCI EIGENVALUES")
    print("=" * 90)
    n_roots = min(n_roots, space.n_determinants)
    n = space.n_determinants
    matvec_calls = 0
    matvec_time = 0.0

    def counted_matvec(c):
        nonlocal matvec_calls, matvec_time
        start_mv = time.perf_counter()
        sigma = moc.matvec(np.asarray(c).reshape(-1))
        matvec_time += time.perf_counter() - start_mv
        matvec_calls += 1
        return sigma

    start = time.perf_counter()
    if ci_method == "dense":
        print("CI eigensolver: dense eigh")
        energies, coefficients = eigh(H, subset_by_index=[0, n_roots - 1])
    elif solver == "davidson":
        print("CI eigensolver: Davidson", flush=True)
        # Start from the lowest diagonal determinant(s); the HF reference is
        # included when it is the lowest one. A random guard direction in
        # Davidson avoids restricting the search to a single symmetry block.
        solved = davidson(counted_matvec, diagonal, n_roots,
                          tol=ci_tol, max_iterations=max_iterations,
                          max_subspace=max_subspace, verbose=ci_verbose)
        energies, coefficients = solved.energies, solved.coefficients
        print(f"Davidson iterations: {solved.iterations}")
        print(f"Davidson restarts:   {solved.restarts}")
        print(f"Davidson final subspace: {solved.subspace_dimension}")
        print(f"Davidson converged:  {solved.converged}")
        if not solved.converged:
            raise RuntimeError(f"Davidson did not converge: max residual "
                               f"{solved.residual_norms.max():.3e} Ha after "
                               f"{solved.matvecs} matvecs")
    elif n == 1:
        energies, coefficients = diagonal.copy(), np.ones((1, 1))
    else:
        print("CI eigensolver: ARPACK", flush=True)
        if n_roots >= n:
            raise ValueError("ARPACK requires roots < CI dimension; use Davidson or dense")
        counted_action = LinearOperator((n, n), matvec=counted_matvec, dtype=float)
        # ARPACK uses a relative convergence criterion; verify absolute
        # residuals below, rather than equating its tol with Davidson's.
        v0 = np.random.default_rng(2026).normal(size=n)
        energies, coefficients = eigsh(counted_action, k=n_roots, which="SA",
                                       tol=min(1e-11, ci_tol * 0.01), v0=v0)
        order = np.argsort(energies)
        energies, coefficients = energies[order], coefficients[:, order]
    eig_time = time.perf_counter() - start
    if ci_method == "moc":
        print(f"Solver matvec calls:     {matvec_calls}")
        print(f"Solver matvec time:      {matvec_time:.3f} s")
        if matvec_calls:
            print(f"Mean matvec time:        {matvec_time / matvec_calls:.6f} s")
        print(f"Solver other time:       {max(0., eig_time - matvec_time):.3f} s")
    # Independent residual check, excluded from eigensolver timing/counters.
    start_check = time.perf_counter()
    residuals = np.linalg.norm(action @ coefficients - coefficients * energies, axis=0)
    verification_time = time.perf_counter() - start_check
    if np.max(residuals) > max(ci_tol, 1e-12):
        raise RuntimeError(f"CI eigenpair residual {np.max(residuals):.3e} Ha exceeds tolerance {ci_tol:.3e} Ha")
    if ci_method == "moc":
        print(f"Cached mixed string matrices: {moc.cached_bytes / 1024**2:.3f} MiB")
    print(f"Independent residual check: {verification_time:.3f} s")
    orth_error = np.max(np.abs(coefficients.T @ coefficients - np.eye(n_roots)))
    m_values = np.array([space.magnetic_number(*d) for d in space])
    sectors = np.unique(m_values)

    print(f"{'Root':>4} {'Energy (Ha)':>18} {'Delta E0 (Ha)':>18} "
          f"{'Residual (Ha)':>14}  M weights")
    for k, energy in enumerate(energies):
        weights = coefficients[:, k]**2
        # Degenerate eigenvectors can mix different M sectors. Report weights
        # rather than rounding <M> to an integer and mislabeling the state.
        sector_weights = [(int(m), float(weights[m_values == m].sum())) for m in sectors]
        label = ", ".join(f"{m}:{w:.6f}" for m, w in sector_weights if w > 1e-8)
        print(f"{k:4d} {energy:18.12f} {energy-energies[0]:18.12f} "
              f"{residuals[k]:14.3e}  {label}")
    print(f"Eigenvector orthogonality error: {orth_error:.3e}")
    print(f"Diagonalization time:            {eig_time:.3f} s")
    if energies[0] > diagonal.min() + 1e-9:
        raise RuntimeError("Lowest CI eigenvalue exceeds the lowest diagonal")

    # Show the largest ground-state determinant amplitudes.
    c = coefficients[:, 0].copy()
    # Fix the arbitrary overall sign for reproducible printed coefficients.
    if c[np.argmax(np.abs(c))] < 0:
        c *= -1
    order = np.argsort(-np.abs(c), kind="stable")[:10]
    print("\nDOMINANT DETERMINANTS OF ROOT 0")
    print(f"{'Rank':>4} {index_header}{'Address':>8} {'Alpha':>12} {'Beta':>12} "
          f"{'M':>4} {'Coefficient':>14} {'Weight (%)':>12}")
    for rank, i in enumerate(order, 1):
        alpha, beta = space.determinant(int(i))
        a = format(alpha, f"0{space.n_orbitals_alpha}b")[::-1]
        b = format(beta, f"0{space.n_orbitals_beta}b")[::-1]
        address = space.address(alpha, beta)
        index_column = f"{i:8d} " if M is not None else ""
        print(f"{rank:4d} {index_column}{address:8d} {a:>12} {b:>12} "
              f"{m_values[i]:4d} {c[i]:+14.9f} {100*c[i]**2:12.6f}")
    if ref_index is not None:
        print(f"UHF reference weight: {100*c[ref_index]**2:.6f}%")
    else:
        print("UHF reference is outside this CI sector.")

    # =========================================================
    # Summary
    # =========================================================

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print(f"UHF energy:              {result.energy:.12f} Ha")
    print(f"FCI energy (root 0):     {energies[0]:.12f} Ha")
    print(f"FCI - UHF:               {energies[0]-result.energy:+.12f} Ha")
    print(f"FCI - min(H_II):         {energies[0]-diagonal.min():+.12f} Ha")
    print("FCI - UHF is a correlation energy only for the corresponding state.")
    print(f"UHF time:                {uhf_time:.3f} s")
    print(f"Virtual orbitals time:   {virtual_time:.3f} s")
    print(f"CI preparation time:     {build_time:.3f} s")
    print(f"CI diagonalization time: {eig_time:.3f} s")
    print(f"CI residual check time:  {verification_time:.3f} s")
    print(f"Total elapsed time:      {time.perf_counter() - total_start:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Li FCI: MOC + Davidson/ARPACK or dense reference")
    magnetic = parser.add_mutually_exclusive_group()
    magnetic.add_argument("--M", "--m", type=int, default=0,
                          help="Fixed total orbital magnetic quantum number (default: 0)")
    magnetic.add_argument("--all-M", dest="M", action="store_const", const=None,
                          help="Include every magnetic sector")
    parser.add_argument("--roots", type=int, default=1, help="Number of lowest CI roots (default: 1)")
    parser.add_argument("--virtual-mode", choices=("confined", "canonical"),
                        default="confined", help="Virtual orbital construction")
    parser.add_argument("--omega", type=float, default=10.0,
                        help="Auxiliary harmonic frequency (atomic units)")
    parser.add_argument("--grid-size", type=int, default=80,
                        help="Number of grid nodes per axis")
    parser.add_argument("--ci-method", choices=("moc", "dense"), default="moc",
                        help="CI Hamiltonian representation (default: MOC)")
    parser.add_argument("--solver", choices=("davidson", "arpack"), default="davidson",
                        help="Iterative solver for MOC")
    parser.add_argument("--ci-tol", type=float, default=1e-9,
                        help="Absolute CI residual tolerance in Ha")
    parser.add_argument("--max-iterations", type=int, default=200,
                        help="Maximum Davidson iterations")
    parser.add_argument("--max-subspace", type=int, default=40,
                        help="Maximum Davidson subspace dimension")
    parser.add_argument("--moc-cache-mib", type=int, default=64,
                        help="MOC intermediate CSR cache limit in MiB")
    parser.add_argument("--quiet-ci", action="store_true", help="Suppress Davidson iteration log")
    args = parser.parse_args()
    if args.roots < 1:
        parser.error("--roots must be positive")
    main(M=args.M, n_roots=args.roots, virtual_mode=args.virtual_mode,
         omega=args.omega, grid_size=args.grid_size, ci_method=args.ci_method,
         solver=args.solver, ci_tol=args.ci_tol, max_iterations=args.max_iterations,
         max_subspace=args.max_subspace, moc_cache_mib=args.moc_cache_mib,
         ci_verbose=not args.quiet_ci)
