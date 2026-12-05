"""Sparse staggered finite differences with parity-reflected ghost nodes."""
import numpy as np
from scipy import sparse as sp
from operators.coefficients import face_weights


def axis_stiffness(axis, parity, order):
    """D.T @ diag(face_weights) @ D with symmetry boundary conditions."""
    n = axis.n
    h = axis.h
    rows = []
    cols = []
    data = []
    # First derivatives at staggered faces, with parity-reflected ghost nodes.
    if order == 4:
        offsets = (-2, -1, 0, 1)
        coeffs = (1 / 24, -9 / 8, 9 / 8, -1 / 24)
    else:
        offsets = (-1, 0)
        coeffs = (-1, 1)
    for face in range(n + 1):
        for off, c in zip(offsets, coeffs):
            j = face + off
            sign = 1
            if j < 0:
                j = -j - 1
                sign *= parity
            if j >= n:
                j = 2 * n - 1 - j
                sign *= -1
            rows.append(face)
            cols.append(j)
            data.append(sign * c / h)
    D = sp.coo_matrix((data, (rows, cols)), shape=(n + 1, n)).tocsr()
    weights = face_weights(axis, order)
    return (D.T @ sp.diags(weights) @ D).tocsc()



def build_fd_laplacian(grid, m, parity=1):
    """Build symmetric -Delta_m in q=sqrt(2w)*u coordinates."""
    if parity not in (-1, 1):
        raise ValueError('parity must be +/-1')
    order = grid.settings.order
    ar = axis_stiffness(grid.r, (-1) ** abs(m), order)
    az = axis_stiffness(grid.z, parity, order)
    wr = sp.diags(1 / np.sqrt(grid.r.w))
    wz = sp.diags(1 / np.sqrt(grid.z.w))
    lr = wr @ ar @ wr + sp.diags(m * m / grid.r.x ** 2)
    lz = wz @ az @ wz
    return (sp.kron(lr, sp.eye(grid.z.n)) + sp.kron(sp.eye(grid.r.n), lz)).tocsc()


def build_laplacian(grid, m, parity=1):
    """Compatibility entry point; dispatch to the selected discretization."""
    if grid.settings.method == 'fem':
        from operators.fem import build_laplacian as fem_laplacian
        return fem_laplacian(grid, m, parity)
    return build_fd_laplacian(grid, m, parity)
