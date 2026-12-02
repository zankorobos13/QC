"""Finite configuration search; the result is a minimum within the candidate set."""

from dataclasses import dataclass
from itertools import chain, combinations, product

from grid.mesh import Grid, GridSettings
from scf.uhf import SCFSettings, UHFResult, run_uhf
from scf.system import Configuration, ElectronicSystem


@dataclass
class SearchResult:
    best: UHFResult | None
    results: list[UHFResult]
    failures: list[tuple[Configuration, str]]


def generate_configurations(
    n_alpha, n_beta, m_values=(-2, -1, 0, 1, 2),
    parities=(1, -1), roots=2, M=None,
):
    """Yield distinct spin occupations, optionally restricted to total M."""
    if roots < 1:
        raise ValueError('roots must be positive')
    pool = list(product(m_values, parities, range(roots)))
    for alpha in combinations(pool, n_alpha):
        for beta in combinations(pool, n_beta):
            configuration = Configuration(alpha, beta)
            if M is None or configuration.M == M:
                yield configuration


def search_ground_state(
    Z, B, configurations=None, *,
    n_alpha=None, n_beta=None, n_electrons=None,
    m_values=(-2, -1, 0, 1, 2), parities=(1, -1), roots=2, M=None,
    grid=GridSettings(), settings=SCFSettings(), max_candidates=1000,
):
    """Compare converged UHF solutions, keeping failed attempts separately."""
    if configurations is None:
        if n_alpha is not None and n_beta is not None:
            configurations = generate_configurations(n_alpha, n_beta, m_values, parities, roots, M)
        elif n_electrons is not None and n_alpha is None and n_beta is None and n_electrons >= 1:
            configurations = chain.from_iterable(
                generate_configurations(a, n_electrons - a, m_values, parities, roots, M)
                for a in range(n_electrons + 1)
            )
        else:
            raise ValueError('specify electron counts or candidates')

    mesh = grid if isinstance(grid, Grid) else Grid(grid)
    results = []
    failures = []
    for i, configuration in enumerate(configurations):
        if i >= max_candidates:
            raise ValueError('candidate limit exceeded; restrict search space')
        try:
            system = ElectronicSystem(Z=Z, B=B, n_alpha=len(configuration.alpha), n_beta=len(configuration.beta))
            result = run_uhf(system, configuration=configuration, grid=mesh, settings=settings)
            if result.converged:
                results.append(result)
            else:
                failures.append((configuration, 'SCF not converged'))
        except (RuntimeError, ValueError) as error:
            failures.append((configuration, str(error)))
    results.sort(key=lambda result: result.total_energy)
    return SearchResult(results[0] if results else None, results, failures)
