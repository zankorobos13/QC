"""Symmetric Poisson Green operator with analytic Gaussian reference."""
import numpy as np
from scipy.sparse.linalg import splu
from scipy.special import erf


class Poisson:

    def __init__(self, grid, reference=True, reference_exponent=1.0):
        if not np.isfinite(reference_exponent) or reference_exponent <= 0:
            raise ValueError('reference exponent must be positive')
        self.grid = grid
        self.reference = reference
        self.exponent = reference_exponent
        self.factors = {}
        self.correction = None

    def factor(self, k, parity):
        key = (abs(k), parity)
        if key not in self.factors:
            self.factors[key] = splu(self.grid.laplacian(*key))
        return self.factors[key]

    def _ref(self):
        if self.correction is None:
            g = self.grid
            a = self.exponent
            # Axial Gaussian density (2*pi times the physical 3D density).
            f = g.sqrtw * (2 * a ** 1.5 / np.sqrt(np.pi) * np.exp(-a * g.radius ** 2))
            v = g.sqrtw * erf(np.sqrt(a) * g.radius) / g.radius
            # Let G0=2 L^-1, d=Vref-G0 fref, and l^T fref=1.
            # G=G0+d l^T+l d^T-(d^T fref) l l^T preserves reciprocity,
            # exactly maps the sampled reference source to its analytic potential,
            # and uses the discrete total charge to fix the leading far-field term.
            d = v - 2 * self.factor(0, 1).solve(f)
            l = g.sqrtw / np.dot(g.sqrtw, f)
            self.correction = (d, l, float(np.dot(d, f)))
        return self.correction

    def solve(self, density, k=0, parity=1):
        g = self.grid
        density = np.asarray(density)
        if density.shape != (g.size,):
            raise ValueError('density must be a flat grid vector')
        f = g.sqrtw * density
        fac = self.factor(k, parity)
        v = 2 * (fac.solve(f.real) + 1j * fac.solve(f.imag)) if np.iscomplexobj(f) else 2 * fac.solve(f)
        if self.reference and k == 0 and (parity == 1):
            d, l, c = self._ref()
            v = v + d * np.dot(l, f) + l * np.dot(d, f) - c * l * np.dot(l, f)
        return v / g.sqrtw

    def pair(self, q, p, k=0, parity=1):
        return self.solve(q.conj() * p / (2 * self.grid.w), k, parity)
