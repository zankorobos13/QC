"""Metric factors and quadrature for the cylindrical FD discretization."""
import numpy as np


def midpoint_weights(axis, A, b, kind):
    """Corrected midpoint measure on one coordinate axis.

    The radial axis contains the cylindrical rho factor. The correction
    retains the leading Euler–Maclaurin endpoint term of v0.3.0.
    """
    weights = axis.h * axis.j * (axis.x if axis.radial else 1)
    if axis.radial:
        derivative = (A * (b if kind == 'atomic' else 1)) ** 2
    else:
        derivative = 2 * A if kind == 'atomic' else 0
    weights[0] -= axis.h ** 2 * derivative / 24
    return weights


def face_weights(axis, order):
    """Quadrature of the derivative bilinear form at staggered faces."""
    weights = axis.h / axis.jf * (axis.faces if axis.radial else np.ones(axis.n + 1))
    weights[[0, -1]] *= 0.5
    if order == 4:
        weights[0] *= 0.75
        weights[1] *= 7 / 6
        weights[2] *= 23 / 24
    return weights
