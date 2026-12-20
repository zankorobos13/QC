"""Single-root adaptive sampling CI and nested EN selection in a fixed basis.

Search follows Tubman et al. (arXiv:1603.02686, 1807.00821), using
actual CI coefficients for the core in the ranking.
The final signed EN correction always uses the complete selected state.
"""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from ci.davidson import davidson
from ci.pt2 import PT2Result, en_pt2
from ci.selection import select, transfer
from ci.sigma.hz import HZ
from ci.sigma.selected import SelectedSigma
from ci.sigma.selected_moc import SelectedMOC
from ci.space import SCISpace
from integrals.tensor import IntegralEngine


@dataclass(frozen=True)
class Iteration:
    size: int
    energy: float
    residual: float
    matvecs: int
    cache_bytes: int
    setup_seconds: float
    davidson_seconds: float
    matvec_seconds: float
    selection_seconds: float


@dataclass(frozen=True)
class SCIResult:
    space: SCISpace
    coefficients: np.ndarray
    energy: float
    pt2: PT2Result
    history: tuple[Iteration, ...]
    stop_reason: str
    pt2_seconds: float

    @property
    def converged(self):
        """Selection is stationary or reached the requested nested size."""
        return self.stop_reason in ('target', 'stationary')


class _Memoized:
    """Bounded scalar reuse within one solve, without modifying the engine."""
    def __init__(self, engine, limit):
        self.basis = engine.basis
        self.one = lru_cache(maxsize=min(8192, limit))(engine.one)
        self.antisym = lru_cache(maxsize=limit)(engine.antisym)


def asci(space: SCISpace, engine=None, *, target_dets=100, core_dets=30,
         method='asci', n_add=20, max_iterations=20, davidson_tol=1e-9,
         min_gap=1e-10, buckets=1, cache_bytes=64 * 1024**2,
         scalar_cache=65536, verbose=False, sigma='selected') -> SCIResult:
    """Solve the lowest root reachable from the supplied nonempty selection.

    sigma='selected', 'moc' or 'hz' chooses the projected Davidson action.
    Selection and full-vector EN-PT2 are identical for all three choices.
    method='asci' replaces determinants until the set is stationary.
    method='nested' adds up to n_add by |EN contribution| per step.
    Check stop_reason and vary target/core sizes for truncation convergence.
    Only seeds determine which disconnected symmetry blocks can be explored.
    """
    if not isinstance(space, SCISpace) or space.n_determinants == 0:
        raise ValueError('supply a nonempty SCISpace in the desired sector')
    for name, value in (('target_dets', target_dets), ('core_dets', core_dets),
                        ('n_add', n_add), ('max_iterations', max_iterations),
                        ('buckets', buckets), ('scalar_cache', scalar_cache)):
        if type(value) is not int or value < (0 if name == 'scalar_cache' else 1):
            raise ValueError(f'invalid {name}')
    if target_dets < space.n_determinants:
        raise ValueError('target_dets smaller than initial selection')
    operators = {'selected': SelectedSigma, 'moc': SelectedMOC, 'hz': HZ}
    if not isinstance(sigma, str) or sigma.lower() not in operators:
        raise ValueError("sigma must be 'selected', 'moc' or 'hz'")
    operator = operators[sigma.lower()]
    if method not in ('asci', 'nested'):
        raise ValueError('unknown selection method')
    if not np.isfinite(min_gap) or min_gap <= 0:
        raise ValueError('min_gap must be positive and finite')
    engine = _Memoized(IntegralEngine(space.basis) if engine is None else engine, scalar_cache)
    guess = None
    history = []
    reason = 'max_iterations'
    previous = None
    for k in range(1, max_iterations + 1):
        start = perf_counter()
        op = operator(space, engine, cache_bytes=cache_bytes)
        prepared = perf_counter()
        root = davidson(op, op.diagonal(), initial=guess, tol=davidson_tol)
        c = root.coefficients[:, 0].copy()
        energy = float(root.energies[0])
        residual = float(np.linalg.norm(op(c) - energy * c))
        if not root.converged or residual > davidson_tol + 1e-12:
            raise RuntimeError(f'Davidson failed at SCI iteration {k}: residual={residual:g}')
        solved = perf_counter()
        proposal = select(space, engine, energy, c, method=method, target_dets=target_dets,
                          core_dets=core_dets, n_add=n_add, min_gap=min_gap, buckets=buckets)
        history.append(Iteration(len(c), energy, residual, root.matvecs, op.cached_bytes,
                                 prepared-start, solved-prepared, root.matvec_time,
                                 perf_counter()-solved))
        del op
        if verbose:
            print(f'SCI {k:3d}  D={len(c):7d}  E={energy:.12f}  residual={residual:.3g}',
                  flush=True)
        if set(proposal) == set(space):
            reason = 'target' if method == 'nested' and len(c) == target_dets else 'stationary'
            break
        if previous == set(proposal):
            reason = 'two_cycle'
            break
        if k < max_iterations:
            previous = set(space)
            new = space.with_determinants(proposal)
            guess = transfer(space, c, new)
            space = new
    start = perf_counter()
    pt2 = en_pt2(space, engine, energy, c, min_gap=min_gap, buckets=buckets)
    return SCIResult(space, c, energy, pt2, tuple(history), reason, perf_counter()-start)
