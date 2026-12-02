"""Old-style public API must preserve the full-grid numerical solution."""
import numpy as np
import pytest
from grid.mesh import make_atomic_mesh
from scf.system import ElectronicSystem
from scf.uhf import run_uhf
from scf.system import BE_PLUS, Configuration
from grid.mesh import GridSettings
from integrals.tensor import IntegralEngine
from scf.occupations import magnetic_sectors, occupation_candidates


def test_automatic_populations():
    system = ElectronicSystem(Z=4, B=0, n_alpha=1, n_beta=2)
    sectors = magnetic_sectors(np.array([0], dtype=int))
    candidates = occupation_candidates(system, sectors)
    assert len(candidates) == 6
    assert len(set(candidates)) == 6
    assert BE_PLUS['1s2_2s'] in candidates
    assert all(len(set(c.beta)) == 2 for c in candidates)


def test_automatic_be_plus():
    system = ElectronicSystem(Z=4, B=0, n_alpha=1, n_beta=2)
    mesh = make_atomic_mesh(24, 24)
    result = run_uhf(system, grid=mesh, m_values=[0])
    explicit = run_uhf(system, configuration=BE_PLUS['1s2_2s'], grid=mesh)
    assert result.converged
    assert result.configuration == explicit.configuration
    assert result.energy == pytest.approx(explicit.energy, abs=1e-9)
    assert result.occupations_alpha == {0: 1}
    assert result.occupations_beta == {0: 2}
    assert len(result.configuration_trials) == 6


def test_fixed_counts_parity_virtuals():
    system = ElectronicSystem(Z=4, B=1, n_alpha=1, n_beta=2)
    result = run_uhf(system, grid=make_atomic_mesh(20, 20), m_values=[0, -1],
                     occupations_alpha={0: 1}, occupations_beta={0: 1, -1: 1},
                     parity_by_m={0: 'even', -1: 'even'},
                     n_orbitals_alpha=2, n_orbitals_beta=3)
    assert result.converged
    assert result.configuration == BE_PLUS['1s2_2p-1']
    assert len(result.configuration_trials) == 1
    assert sum(result.orbital_counts_alpha.values()) == 2
    assert sum(result.orbital_counts_beta.values()) == 3
    assert all(o.sector.m in [0, -1] and o.sector.parity == 1 for o in result.orbitals)
    assert IntegralEngine(result).determinant_energy() == pytest.approx(result.energy, abs=1e-8)


def test_m_search_one_electron():
    system = ElectronicSystem(Z=1, B=0, n_alpha=0, n_beta=1)
    result = run_uhf(system, grid=GridSettings(12, 12), m_values=[-1, 0, 1])
    assert result.configuration.beta == ((0, 1, 0),)
    assert len(result.configuration_trials) == 6


@pytest.mark.parametrize('kwargs', [dict(m_values=[]), dict(m_values=[0], occupations_beta={0: 2}),
                                    dict(m_values=[0], parity_by_m={1: 'even'}),
                                    dict(m_values=[0, -1], max_candidates=1),
                                    dict(m_values=[0], configuration=Configuration(beta=(0,)))])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        run_uhf(ElectronicSystem(Z=1, B=0, n_alpha=0, n_beta=1), grid=GridSettings(12, 12), **kwargs)
