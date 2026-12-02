"""Sparse shift-invert eigenproblems and occupied-subspace linear algebra."""

import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigh, svd
from scipy.sparse.linalg import LinearOperator, eigsh, splu


def low_eigen(A, n, shift, extra=None, v0=None):
    """Return n eigenpairs nearest a shift below the desired spectrum.

    ``extra=(W, sign)`` represents the signed low-rank update
    W diag(sign) W.T. The Woodbury identity supplies its inverse without
    assembling a dense Fock matrix.
    """
    size = A.shape[0]
    if not 0 < n < size:
        raise ValueError('invalid number of eigenvectors')
    lu = splu(A - shift * sp.eye(size, format='csc'))
    if extra is None or extra[0].shape[1] == 0:
        matrix = A
        inverse = LinearOperator(A.shape, matvec=lu.solve, dtype=float)
    else:
        W, sign = extra
        Y = lu.solve(W)
        small_matrix = np.diag(sign) + W.T @ Y

        def matvec(x):
            return A @ x + W @ (sign * (W.T @ x))

        def inverse_matvec(x):
            y = lu.solve(x)
            return y - Y @ np.linalg.solve(small_matrix, W.T @ y)

        matrix = LinearOperator(A.shape, matvec=matvec, dtype=float)
        inverse = LinearOperator(A.shape, matvec=inverse_matvec, dtype=float)

    energies, vectors = eigsh(
        matrix, k=n, sigma=shift, which='LM', OPinv=inverse,
        tol=2e-12, v0=v0, ncv=min(size, max(20, 2 * n + 8)),
    )
    indices = np.argsort(energies)
    return (energies[indices], vectors[:, indices])


def align(old, new):
    """Align two occupied subspaces by orthogonal Procrustes rotation."""
    U, _, Vt = svd(new.T @ old, full_matrices=False)
    return new @ (U @ Vt)


def orth(x):
    """Symmetric (Loewdin) orthonormalization of weighted grid vectors."""
    eigenvalues, vectors = eigh(x.T @ x)
    if eigenvalues.min() < 1e-12:
        raise RuntimeError('linearly dependent occupied vectors')
    return x @ (vectors / np.sqrt(eigenvalues) @ vectors.T)


def _shift(system, s):
    return -max(5.0, system.Z ** 2 * 1.5) + system.B * (s.m / 2 + s.spin / 2)


def canonical(fock, s, count, guess=None, tol=2e-07, maxiter=45):
    """Solve a frozen Fock eigenproblem with adaptive exchange compression."""
    A = fock.local(s)
    shift = _shift(fock.system, s)
    if guess is None or guess.shape[1] != count:
        _, guess = low_eigen(A, count, shift)
    for _ in range(maxiter):
        energies, vectors = low_eigen(A, count, shift, fock.compressed(s, guess), guess[:, 0])
        applied = fock.apply(s, vectors)
        residual = np.linalg.norm(applied - vectors * energies, axis=0).max()
        if residual < tol:
            return (energies, vectors, float(residual))
        guess = vectors
    raise RuntimeError(f'canonical eigensolver not converged for {s}: residual {residual:g}')
