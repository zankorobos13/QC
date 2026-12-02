"""Full-grid UHF with matrix-free nonlocal exchange and signed ACE."""
from dataclasses import dataclass, field, replace
from collections import Counter
import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence
from scipy.linalg import eigh
from grid.mesh import Grid, GridSettings
from integrals.poisson import Poisson
from orbitals.basis import Orbital
from scf.system import Sector, ElectronicSystem, Configuration
from orbitals.eigensolver import low_eigen, align, orth, _shift
from orbitals.solver import add_virtuals
from scf.fock import Fock
from scf.occupations import magnetic_sectors, occupation_candidates


@dataclass(frozen=True)
class SCFSettings:
    max_iterations: int = 150
    energy_tolerance: float = 1e-10
    residual_tolerance: float = 2e-07
    damping: float = 0.25
    poisson_reference: bool = True
    reference_exponent: float = 1.0
    verbose: bool = False

    def __post_init__(self):
        if (
            not 0 <= self.damping < 1
            or self.max_iterations < 1
            or self.energy_tolerance <= 0
            or self.residual_tolerance <= 0
            or self.reference_exponent <= 0
        ):
            raise ValueError('invalid SCF settings')


@dataclass(frozen=True)
class ConfigurationTrial:
    """Diagnostic record of one shorthand configuration attempt."""

    configuration: Configuration
    energy: float | None
    converged: bool
    error: str | None = None


@dataclass
class UHFResult:
    system: ElectronicSystem
    configuration: Configuration
    grid: Grid
    poisson: Poisson
    orbitals: list[Orbital]
    total_energy: float
    converged: bool
    iterations: int
    residual: float
    history: list[tuple[int, float, float, float]] = field(default_factory=list)
    configuration_trials: list[ConfigurationTrial] = field(default_factory=list)

    @property
    def energy(self):
        """Total electronic energy (alias for total_energy)."""
        return self.total_energy

    @property
    def residual_norm(self):
        return self.residual

    def _counts(self, spin, occupied_only):
        orbitals = self.occupied if occupied_only else self.orbitals
        return dict(Counter(o.sector.m for o in orbitals if o.sector.spin == spin))

    @property
    def occupations_alpha(self):
        return self._counts(1, True)

    @property
    def occupations_beta(self):
        return self._counts(-1, True)

    @property
    def orbital_counts_alpha(self):
        return self._counts(1, False)

    @property
    def orbital_counts_beta(self):
        return self._counts(-1, False)

    @property
    def occupied(self):
        return [o for o in self.orbitals if o.occupied]

    @property
    def binding_energy(self):
        threshold = sum(
            (o.sector.m + abs(o.sector.m) + o.sector.spin + 1) * self.system.B / 2
            for o in self.occupied
        )
        return threshold - self.total_energy

    @property
    def orbital_energies_alpha(self):
        return np.array([o.energy for o in self.orbitals if o.sector.spin == 1])

    @property
    def orbital_energies_beta(self):
        return np.array([o.energy for o in self.orbitals if o.sector.spin == -1])


def _initial_occupied(system, grid, occupations, initial):
    """Use core-Hamiltonian orbitals, or a compatible starting guess."""
    coefficients = {}
    for sector, roots in occupations.items():
        h = grid.hamiltonian(system.Z, system.B, sector.m, sector.spin, sector.parity)
        _, vectors = low_eigen(h, max(roots) + 1, _shift(system, sector))
        coefficients[sector] = vectors[:, roots]
        if initial is not None and sector in initial:
            if initial[sector].shape == coefficients[sector].shape:
                coefficients[sector] = orth(initial[sector])
    return coefficients


def _update_occupied(system, fock, occupations, coefficients, damping):
    """Diagonalize the compressed Fock operator and mix occupied subspaces."""
    updated = {}
    for sector, roots in occupations.items():
        old = coefficients[sector]
        _, vectors = low_eigen(
            fock.local(sector), max(roots) + 1, _shift(system, sector),
            fock.compressed(sector, old), old[:, 0],
        )
        aligned = align(old, vectors[:, roots])
        updated[sector] = orth(damping * old + (1 - damping) * aligned)
    return updated


def _occupied_orbitals(fock, occupations, coefficients):
    """Diagonalize Fock within the occupied subspace (no density change)."""
    orbitals = []
    for sector, roots in occupations.items():
        C = coefficients[sector]
        Y = fock.apply(sector, C)
        energies, rotation = eigh((C.T @ Y + Y.T @ C) / 2)
        vectors = C @ rotation
        for i, root in enumerate(roots):
            orbitals.append(Orbital(sector, root, float(energies[i]), vectors[:, i], True))
    return orbitals


def _run_fixed_uhf(system, configuration, grid, settings, initial=None):
    """Optimize the occupied subspace for explicit spin/m/parity occupations."""
    configuration.validate(system)
    occupations = configuration.occupations()
    poisson = Poisson(
        grid, settings.poisson_reference, settings.reference_exponent * system.Z**2,
    )
    coefficients = _initial_occupied(system, grid, occupations, initial)
    history = []
    previous_energy = np.inf
    converged = False

    for iteration in range(1, settings.max_iterations + 1):
        fock = Fock(system, grid, poisson, coefficients)
        energy = fock.energy()
        residual = fock.residual()
        delta_energy = abs(energy - previous_energy)
        history.append((iteration, energy, delta_energy, residual))
        if settings.verbose:
            print(
                f'SCF {iteration:3d} E={energy:+.12f} '
                f'dE={delta_energy:.2e} residual={residual:.2e}', flush=True,
            )
        if delta_energy < settings.energy_tolerance and residual < settings.residual_tolerance:
            converged = True
            break
        if iteration == settings.max_iterations:
            break
        coefficients = _update_occupied(
            system, fock, occupations, coefficients, settings.damping,
        )
        previous_energy = energy

    orbitals = _occupied_orbitals(fock, occupations, coefficients)
    return UHFResult(
        system, configuration, grid, poisson, orbitals, energy,
        converged, iteration, residual, history,
    )


def run_uhf(
    system: ElectronicSystem,
    grid: GridSettings | Grid = GridSettings(),
    m_values=None,
    *,
    occupations_alpha=None,
    occupations_beta=None,
    parity_by_m=None,
    n_orbitals_alpha: int | None = None,
    n_orbitals_beta: int | None = None,
    max_iterations=None,
    energy_tolerance=None,
    residual_tolerance=None,
    damping=None,
    verbose=None,
    configuration: Configuration | None = None,
    settings: SCFSettings = SCFSettings(),
    virtual_sectors=None,
    initial=None,
    max_candidates=1000,
) -> UHFResult:
    """Full-grid UHF; explicit configuration or magnetic-sector API.

    Omitted occupations mean search all populations for the given spin counts.
    A dictionary {m: count} fixes that spin's magnetic occupations. Both z
    parities are allowed unless restricted by parity_by_m. Only lowest
    contiguous roots of each sector are searched. This is a finite search.
    n_orbitals_alpha/beta count occupied plus virtual orbitals AFTER SCF.
    Direct SCF keyword overrides are optional; explicit configuration is keyword-only.
    """
    overrides = dict(max_iterations=max_iterations, energy_tolerance=energy_tolerance,
                     residual_tolerance=residual_tolerance, damping=damping, verbose=verbose)
    settings = replace(settings, **{k: v for k, v in overrides.items() if v is not None})
    mesh = grid if isinstance(grid, Grid) else Grid(grid)
    if configuration is None:
        if m_values is None:
            raise ValueError('specify m_values or an explicit configuration')
        sectors = magnetic_sectors(m_values, parity_by_m)
        candidates = occupation_candidates(system, sectors, occupations_alpha,
                                          occupations_beta, max_candidates)
        if initial is not None and len(candidates) != 1:
            raise ValueError('initial orbitals require a unique configuration')
        if virtual_sectors is None:
            virtual_sectors = sectors
        if len(candidates) == 1:
            result = _run_fixed_uhf(system, candidates[0], mesh, settings, initial)
            result.configuration_trials = [ConfigurationTrial(
                result.configuration, result.total_energy, result.converged,
                None if result.converged else 'SCF not converged')]
        else:
            result = _choose_configuration(system, candidates, mesh, settings)
    else:
        if any(x is not None for x in (m_values, occupations_alpha, occupations_beta, parity_by_m)):
            raise ValueError('configuration and magnetic-sector inputs are mutually exclusive')
        configuration.validate(system)
        if configuration.is_explicit:
            result = _run_fixed_uhf(system, configuration, mesh, settings, initial)
        else:
            if initial is not None:
                raise ValueError('initial orbitals require an explicit configuration')
            result = _resolve_configuration(system, configuration, mesh, settings)

    if n_orbitals_alpha is not None or n_orbitals_beta is not None:
        if not result.converged:
            raise RuntimeError('SCF not converged; refusing virtual orbitals')
        add_virtuals(
            result, n_orbitals_alpha, n_orbitals_beta,
            virtual_sectors, settings.residual_tolerance,
        )
    return result


def _resolve_configuration(system, configuration, grid, settings):
    return _choose_configuration(system, configuration.candidates(), grid, settings)


def _choose_configuration(system, candidates, grid, settings):
    """Keep only the best converged result in memory; report every attempt."""
    best = None
    trials = []
    for candidate in candidates:
        if settings.verbose:
            print(f'Trying {candidate}', flush=True)
        try:
            result = _run_fixed_uhf(system, candidate, grid, settings)
        except (RuntimeError, ValueError, ArpackNoConvergence, np.linalg.LinAlgError) as exc:
            trials.append(ConfigurationTrial(candidate, None, False, str(exc)))
            continue
        trials.append(ConfigurationTrial(
            candidate, result.total_energy, result.converged,
            None if result.converged else 'SCF not converged',
        ))
        if result.converged and np.isfinite(result.total_energy):
            if best is None or result.total_energy < best.total_energy:
                best = result
    if best is None:
        raise RuntimeError(f'No converged shorthand configuration: {trials}')
    best.configuration_trials = trials
    return best


