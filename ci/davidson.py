"""Real symmetric, matrix-free block Davidson eigensolver.

Uses diagonal preconditioning and a thick restart. The operator is supplied
as a callable (e.g. MOC.matvec) or an object with a matvec method. Neither
CI-specific indexing nor integral evaluation belongs in this module.
"""
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True)
class DavidsonResult:
    energies: np.ndarray
    coefficients: np.ndarray  # columns are Ritz vectors
    residual_norms: np.ndarray
    converged: bool
    iterations: int
    matvecs: int
    restarts: int
    subspace_dimension: int
    matvec_time: float


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _real_array(value, name):
    a = np.asarray(value)
    if np.iscomplexobj(a):
        raise TypeError(f'{name} must be real')
    a = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} contains non-finite values')
    return a


def _orthogonalize(x, V, extra=()):
    """Two-pass Gram--Schmidt; reject linearly dependent corrections."""
    x = x.copy()
    norm = np.linalg.norm(x)
    if norm == 0 or not np.isfinite(norm):
        return None
    x /= norm
    for _ in range(2):
        if V.shape[1]:
            x -= V @ (V.T @ x)
        for q in extra:
            x -= q * np.dot(q, x)
    norm = np.linalg.norm(x)
    return x / norm if norm > 1e-12 else None


def davidson(operator, diagonal, n_roots=1, *, initial=None, tol=1e-9,
             max_iterations=200, max_subspace=40, denominator_floor=1e-8,
             seed=2026, verbose=False):
    """Compute the lowest algebraic eigenpairs of a real symmetric operator.

    Parameters
    ----------
    operator : callable or object with matvec
        Maps a real vector of length n to H @ vector.
    diagonal : array_like, shape (n,)
        Diagonal of the same operator, in the same coefficient order.
    initial : array_like, shape (n,) or (n, k), optional
        Initial guesses (e.g. HF determinant or previous SCI vectors).
        Missing independent guesses are filled from low diagonal entries.
        Default coordinate guesses receive a small seeded random perturbation;
        additional random directions are added if space permits. This reduces
        the risk of missing an unintended invariant symmetry subspace.
        Explicit user guesses are not perturbed.
    tol : float
        Absolute Euclidean residual tolerance in energy units, for every root.
    max_subspace : int
        Maximum number of stored basis vectors (and their sigma vectors).
        Must exceed n_roots unless the entire space is requested.

    Returns
    -------
    DavidsonResult
        On iteration exhaustion returns the last Ritz pairs with
        converged=False. No dense determinant Hamiltonian is constructed.
        Assumes a symmetric operator; residual convergence alone does not
        certify the global ordering if the initial subspace misses a sector.
    """
    d = _real_array(diagonal, 'diagonal')
    if d.ndim != 1 or not d.size:
        raise ValueError('diagonal must be a nonempty one-dimensional array')
    n = d.size
    k = _positive_integer(n_roots, 'n_roots')
    limit = min(n, _positive_integer(max_subspace, 'max_subspace'))
    max_iterations = _positive_integer(max_iterations, 'max_iterations')
    if k > n or limit < k or (k < n and limit == k):
        raise ValueError('require n_roots <= dimension and room for subspace expansion')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be positive and finite')
    if not np.isfinite(denominator_floor) or denominator_floor <= 0:
        raise ValueError('denominator_floor must be positive and finite')
    matvec = getattr(operator, 'matvec', operator)
    if not callable(matvec):
        raise TypeError('operator must be callable or have a matvec method')
    if hasattr(operator, 'shape') and tuple(operator.shape) != (n, n):
        raise ValueError('operator shape does not match diagonal')

    rng = np.random.default_rng(seed)
    V = np.empty((n, limit), order='F')
    W = np.empty_like(V, order='F')
    m = calls = restarts = 0
    action_time = 0.0

    def append(q):
        nonlocal m, calls, action_time
        start = perf_counter()
        sigma = matvec(q)
        action_time += perf_counter() - start
        calls += 1
        sigma = _real_array(sigma, 'sigma')
        if sigma.shape != (n,):
            raise ValueError('matvec must return a flat vector of the correct length')
        V[:, m] = q
        W[:, m] = sigma
        m += 1

    if initial is not None:
        guesses = _real_array(initial, 'initial')
        if guesses.ndim == 1:
            guesses = guesses[:, None]
        if guesses.ndim != 2 or guesses.shape[0] != n or guesses.shape[1] > limit:
            raise ValueError('initial must have shape (n,) or (n, k) within max_subspace')
        for x in guesses.T:
            q = _orthogonalize(x, V[:, :m])
            if q is not None:
                append(q)
    if m < k:
        for i in np.argsort(d, kind='stable'):
            x = np.zeros(n)
            x[i] = 1.0
            if k < n:
                noise = rng.standard_normal(n)
                x += 1e-3 * noise / np.linalg.norm(noise)
            q = _orthogonalize(x, V[:, :m])
            if q is not None:
                append(q)
            if m >= k:
                break
    # Independent random guards help with disconnected symmetry sectors and
    # degenerate roots. A full subspace can be restarted before expansion.
    for _ in range(min(k, limit - m)):
        q = _orthogonalize(rng.standard_normal(n), V[:, :m])
        if q is not None:
            append(q)

    for iteration in range(1, max_iterations + 1):
        v, w = V[:, :m], W[:, :m]
        projected = v.T @ w
        projected = (projected + projected.T) * 0.5
        theta, y = eigh(projected, check_finite=False)
        energies = theta[:k].copy()
        coefficients = v @ y[:, :k]
        sigma = w @ y[:, :k]
        residual = sigma - coefficients * energies
        norms = np.linalg.norm(residual, axis=0)
        converged = bool(np.all(norms <= tol))
        if verbose:
            print(f'DAVIDSON {iteration:4d}: dim={m:3d}  matvecs={calls:4d}  '
                  f'E0={energies[0]:.12f}  max|r|={norms.max():.3e}', flush=True)
        if converged or iteration == max_iterations:
            return DavidsonResult(energies, coefficients, norms, converged,
                                  iteration, calls, restarts, m, action_time)

        corrections = []
        for j in np.flatnonzero(norms > tol):
            denom = energies[j] - d
            small = np.abs(denom) < denominator_floor
            denom[small] = np.where(denom[small] < 0, -denominator_floor, denominator_floor)
            q = _orthogonalize(residual[:, j] / denom, v, corrections)
            if q is None:
                q = _orthogonalize(residual[:, j], v, corrections)
            if q is not None:
                corrections.append(q)
        # A full subspace or near-dependent corrections can leave no direction.
        # Restart first if possible; otherwise report nonconvergence honestly.
        if not corrections and m < n:
            q = _orthogonalize(rng.standard_normal(n), v)
            if q is not None:
                corrections.append(q)
        if not corrections:
            return DavidsonResult(energies, coefficients, norms, False,
                                  iteration, calls, restarts, m, action_time)

        if m + len(corrections) > limit:
            # Keep the lowest Ritz vectors, including extra nearby roots when
            # capacity allows. Rotate cached H V with exactly the same matrix.
            keep = min(m, 2 * k, max(k, limit - len(corrections)))
            new_v = v @ y[:, :keep]
            new_w = w @ y[:, :keep]
            V[:, :keep] = new_v
            W[:, :keep] = new_w
            m = keep
            restarts += 1
        for q in corrections[:limit - m]:
            append(q)

    raise AssertionError('unreachable')
