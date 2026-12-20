"""Profile rows select auxiliary frequencies independently by absolute m."""
from copy import copy

import numpy as np
import pytest

from ci.hamiltonian import build_ci_hamiltonian
from ci.sigma.hz import HZ
from ci.sigma.moc import MOC
from ci.space import FCISpace
from grid.mesh import make_atomic_mesh
from integrals.tensor import IntegralEngine
from orbitals.basis import build_orbital_basis
from orbitals.virtuals import add_correlation_virtuals
from scf.system import Configuration, ElectronicSystem
from scf.uhf import run_uhf


@pytest.fixture(scope='module')
def lithium():
    cfg = Configuration(alpha=[(0, 1, 0)], beta=[(0, 1, 0), (0, 1, 1)])
    hf = run_uhf(ElectronicSystem(3, 1, 2, B=1), make_atomic_mesh(20, 20),
                 configuration=cfg, max_iterations=150)
    assert hf.converged
    return hf


def virtuals(hf):
    return {(o.sector, o.root): o for o in hf.orbitals if not o.occupied}


def test_mixed_profile_against_independent_scalar_runs(lithium):
    actual = add_correlation_virtuals(copy(lithium), profile=[(2, 1, 3.), (1, 2), (0, 1, 7.)],
                                      omega=5.)
    reference = {}
    for counts, frequency in [
        ({(0, 1): 2, (0, -1): 1}, 3.),
        ({(1, 1): 1, (-1, 1): 1, (1, -1): 2, (-1, -1): 2}, 5.),
        ({(-2, -1): 1, (2, -1): 1}, 7.),
    ]:
        reference.update(virtuals(add_correlation_virtuals(copy(lithium), counts, omega=frequency)))
    orbitals = virtuals(actual)
    assert orbitals.keys() == reference.keys()
    for key, orbital in orbitals.items():
        ref = reference[key]
        assert abs(orbital.energy - ref.energy) < 1e-10
        assert abs(abs(orbital.q @ ref.q) - 1) < 1e-10
    assert actual.energy == lithium.energy
    assert build_orbital_basis(actual).check_orthonormality(1e-10)


def test_uniform_profile_preserves_fci(lithium):
    counts = {(0, 1): 2, (0, -1): 1, (-1, 1): 1, (1, 1): 1}
    old = add_correlation_virtuals(copy(lithium), counts, omega=4.)
    new = add_correlation_virtuals(copy(lithium), profile=[(2, 1, 4.), (1, 0, 4.)])
    def spectrum(hf):
        space = FCISpace(build_orbital_basis(hf), M=0)
        return np.linalg.eigvalsh(build_ci_hamiltonian(space))
    np.testing.assert_allclose(spectrum(old), spectrum(new), atol=1e-10, rtol=0)


def test_mixed_profile_hz_moc_dense(lithium):
    hf = add_correlation_virtuals(copy(lithium), profile=[(2, 1, 3.), (1, 0, 6.)])
    basis = build_orbital_basis(hf)
    space = FCISpace(basis, M=0)
    engine = IntegralEngine(basis)
    h = build_ci_hamiltonian(space, engine)
    c = np.random.default_rng(42).normal(size=len(h))
    for op in (HZ, MOC):
        np.testing.assert_allclose(op(space, engine)(c), h @ c, atol=1e-10, rtol=0)


@pytest.mark.parametrize('row', [(1,), (1, 2, 3, 4), (True, 1), (-1, 2), (1, 1.5),
                                 (1, 1, 0), (1, 1, -1), (1, 1, True), (1, 1, np.inf),
                                 (1, 1, np.nan), (1, 1, '3')])
def test_bad_row_leaves_uhf_intact(lithium, row):
    hf = copy(lithium)
    with pytest.raises(ValueError):
        add_correlation_virtuals(hf, profile=[(1, 0, 2.), row])
    assert hf.orbitals is lithium.orbitals


def test_reject_ambiguous_counts(lithium):
    with pytest.raises(ValueError, match='profile'):
        add_correlation_virtuals(copy(lithium), {(0, 1): 1}, profile=[(1, 0, 2.)])
