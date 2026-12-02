"""Regression tests for the shorthand configuration API."""

import pytest
from scf.system import BE_PLUS, Configuration, ElectronicSystem
from grid.mesh import GridSettings
from integrals.tensor import IntegralEngine
from scf.uhf import SCFSettings, run_uhf
from scf.sequence import run_sequence
from scf.search import search_ground_state


def test_integer_and_mixed_candidates():
    configuration = Configuration(alpha=0, beta=[(0, 1, 0), 0, -1])
    candidates = list(configuration.candidates())
    assert len(candidates) == 8
    assert configuration.M == -1
    assert configuration.Sz == -1
    for candidate in candidates:
        assert candidate.is_explicit and candidate.M == configuration.M
        assert (0, 1, 0) in candidate.beta
        assert len(set(candidate.beta)) == 3
        assert len(candidate.occupations()) >= 3
    assert any(((0, 1, 1) in c.beta for c in candidates))
    assert any(((0, -1, 0) in c.beta for c in candidates))


def test_repeated_m_uses_distinct_roots():
    candidates = list(Configuration(beta=(0, 0)).candidates())
    assert len(candidates) == 3
    assert candidates[0].beta == ((0, 1, 0), (0, 1, 1))
    assert candidates[1].beta == ((0, 1, 0), (0, -1, 0))
    assert candidates[2].beta == ((0, -1, 0), (0, -1, 1))


def test_explicit_and_short_be_plus_agree():
    system = ElectronicSystem(Z=4, B=1, n_alpha=1, n_beta=2)
    grid = GridSettings(24, 24)
    explicit = run_uhf(system, configuration=BE_PLUS['1s2_2p-1'], grid=grid)
    short = run_uhf(system, configuration=Configuration(alpha=(0,), beta=(0, -1)), grid=grid)
    assert explicit.converged and short.converged
    assert short.configuration == explicit.configuration
    assert short.total_energy == pytest.approx(explicit.total_energy, abs=1e-09)
    assert len(short.configuration_trials) == 8
    assert short.total_energy == min((t.energy for t in short.configuration_trials if t.converged))
    assert abs(IntegralEngine(short).determinant_energy() - short.total_energy) < 1e-09


def test_shorthand_sequence_locks_configuration():
    system = ElectronicSystem(Z=1, B=0, n_alpha=0, n_beta=1)
    results, _ = run_sequence(system, Configuration(beta=(0,)), (12, 16, 20))
    assert len(results[0].configuration_trials) == 2
    assert all((r.configuration == results[0].configuration for r in results))
    assert all((not r.configuration_trials for r in results[1:]))


def test_shorthand_virtuals_and_search():
    system = ElectronicSystem(Z=1, B=1, n_alpha=0, n_beta=1)
    config = Configuration(beta=(0,))
    result = run_uhf(system, configuration=config, grid=GridSettings(16, 16), n_orbitals_beta=2,
                     virtual_sectors=[(0, 1), (0, -1)])
    assert len(result.orbitals) == 2
    assert result.configuration.is_explicit
    search = search_ground_state(1, 1, [config], grid=GridSettings(16, 16))
    assert search.best.configuration == result.configuration


def test_failed_candidates_are_not_selected():
    with pytest.raises(RuntimeError, match='No converged shorthand'):
        run_uhf(ElectronicSystem(Z=1, B=0, n_alpha=0, n_beta=1), configuration=Configuration(beta=(0,)),
                grid=GridSettings(12, 12), settings=SCFSettings(max_iterations=1))


def test_mixed_duplicate_and_electron_count_rejected():
    with pytest.raises(ValueError, match='duplicate'):
        list(Configuration(beta=((0, 1, 0), 0, (0, 1, 0))).candidates())
    with pytest.raises(ValueError, match='electron counts'):
        run_uhf(ElectronicSystem(Z=1, B=0, n_alpha=0, n_beta=1), configuration=Configuration(beta=(0, 0)))
