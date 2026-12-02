"""Polynomial Richardson extrapolation. Do not equate fit error to a rigorous bound."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Extrapolation:
    energy: float
    powers: tuple
    residual: float
    coefficients: tuple

def richardson(sizes, energies, powers=(0, 2, 3)):
    n = np.asarray(sizes, float)
    e = np.asarray(energies, float)
    powers = tuple(powers)
    if n.ndim != 1 or n.shape != e.shape or len(n) < len(powers) or (len(set(n)) != len(n)) or (min(n) <= 0) or (not powers) or (powers[0] != 0) or (len(set(powers)) != len(powers)):
        raise ValueError('invalid Richardson data')
    x = max(n) / n
    X = np.column_stack([x ** p for p in powers])
    c, *_ = np.linalg.lstsq(X, e, rcond=None)
    return Extrapolation(float(c[0]), powers, float(np.linalg.norm(X @ c - e)), tuple(map(float, c)))
