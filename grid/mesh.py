"""Atomic grid geometry for mapped nodal FEM or midpoint FDM."""
from dataclasses import dataclass
from functools import partial
from numbers import Integral
import numpy as np
from operators.coefficients import midpoint_weights
from operators.finite_difference import build_laplacian
from operators.hamiltonian import build_hamiltonian
from operators.fem import setup_axis


@dataclass(frozen=True)
class GridSettings:
    n_rho: int = 80
    n_z: int = 80
    A_rho: float = 1.0
    A_z: float = 1.0
    b: float = 0.3
    order: int = 4
    mapping: str = 'atomic'
    method: str = 'fem'

    def __post_init__(self):
        sizes = (self.n_rho, self.n_z)
        scales = (self.A_rho, self.A_z, self.b)
        if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 6 for n in sizes):
            raise ValueError('grid dimensions must be integers >= 6')
        if any(not np.isfinite(a) or a <= 0 for a in scales):
            raise ValueError('grid scales must be positive and finite')
        if self.order not in (2, 4) or self.mapping not in ('atomic', 'plain') or self.method not in ('fem', 'fdm'):
            raise ValueError('invalid scheme')

    @classmethod
    def for_atom(cls, Z, B, n_rho=80, n_z=80, **kwargs):
        """Optional scale estimate, not the published Be+ benchmark grid.

        Shrinks the radial scale when the Landau length becomes shorter than
        the nuclear length. Validate the resulting grid for each configuration.
        """
        if Z <= 0 or B < 0:
            raise ValueError('invalid atom/field')
        return cls(n_rho, n_z, A_rho=4 / max(Z, np.sqrt(B)), A_z=4 / Z, **kwargs)

def mapping(t, A, b, kind='atomic'):
    t = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(t)) or np.any(np.abs(t) >= 1):
        raise ValueError('mathematical coordinates must lie in (-1, 1)')
    if not np.isfinite(A) or A <= 0 or not np.isfinite(b) or b <= 0:
        raise ValueError('grid scales must be positive and finite')
    if kind not in ('atomic', 'plain'):
        raise ValueError('unknown coordinate transformation')
    a = np.abs(t)
    if kind == 'plain':
        return (A * t / (1 - t * t), A * (1 + t * t) / (1 - t * t) ** 2)
    return (A * (a + b) * t / (1 - t * t), A * (2 * a + b * (1 + t * t)) / (1 - t * t) ** 2)


class Axis:

    def __init__(self, n, A, b, kind, radial, order=4, method='fem'):
        self.n = n
        self.radial = radial
        # A finite outer face at t=1-1/(2N) avoids evaluating the pole.
        # R_max grows proportionally to N, as in a run-away sequence.
        self.tmax = 1 - 0.5 / n
        self.h = self.tmax / n
        self.t = (np.arange(n) + 0.5) * self.h
        self.x, self.j = mapping(self.t, A, b, kind)
        self.faces, self.jf = mapping(np.arange(n + 1) * self.h, A, b, kind)
        self.w = midpoint_weights(self, A, b, kind)
        if method == 'fem':
            setup_axis(self, order, partial(mapping, A=A, b=b, kind=kind))

    @property
    def mathematical(self):
        return self.t

    @property
    def physical(self):
        return self.x

    @property
    def jacobian(self):
        return self.j

    @property
    def step(self):
        """Reference mathematical spacing (not local GLL node spacing)."""
        return self.h

    @property
    def size(self):
        return self.n


class Grid:

    def __init__(self, settings=GridSettings()):
        self.settings = settings
        self.r = Axis(settings.n_rho, settings.A_rho, settings.b, settings.mapping, True, settings.order, settings.method)
        self.z = Axis(settings.n_z, settings.A_z, settings.b, settings.mapping, False, settings.order, settings.method)
        self.shape = (self.r.n, self.z.n)
        self.size = self.r.n * self.z.n
        self.rho, self.zz = [x.ravel() for x in np.meshgrid(self.r.x, self.z.x, indexing='ij')]
        self.radius = np.hypot(self.rho, self.zz)
        self.w = np.outer(self.r.w, self.z.w).ravel()
        self.sqrtw = np.sqrt(self.w)
        self._lap = {}

    def laplacian(self, m, parity=1):
        """Cached symmetric -Delta_m in the chosen discretization."""
        key = (abs(m), parity)
        if key not in self._lap:
            self._lap[key] = build_laplacian(self, m, parity)
        return self._lap[key]

    def physical(self, q):
        return np.asarray(q) / np.sqrt(2 * self.w)

    def hamiltonian(self, Z, B, m, spin, parity=1):
        """Convenience access to the actual one-electron operator."""
        return build_hamiltonian(self, Z, B, m, spin, parity)


def make_atomic_mesh(n_rho=80, n_z=80, A_rho=1.0, A_z=1.0, b=0.3,
                     *, order=4, mapping='atomic', method='fem'):
    """Complete weighted Grid. FEM by default; method='fdm' restores midpoint FDM."""
    return Grid(GridSettings(n_rho, n_z, A_rho, A_z, b, order, mapping, method))


def atomic_poisson_map(t, A, b):
    """Physical coordinates of the Atomic Poisson transformation."""
    return mapping(t, A, b, 'atomic')[0]


def atomic_poisson_jacobian(t, A, b):
    """Analytic derivative of the Atomic Poisson transformation."""
    return mapping(t, A, b, 'atomic')[1]
