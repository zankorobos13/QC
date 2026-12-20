"""Common interface for real CI actions in local determinant order."""
from numbers import Integral

import numpy as np
from scipy.sparse.linalg import LinearOperator

from ci.slater_condon import SlaterCondon


class ProjectedOperator:
    """Shared Davidson diagonal and cache accounting, independent of matvec."""

    dtype = np.dtype(float)

    def __init__(self, space, engine, cache_bytes):
        if (isinstance(cache_bytes, (bool, np.bool_))
                or not isinstance(cache_bytes, Integral) or cache_bytes < 0):
            raise ValueError('cache_bytes must be a nonnegative integer')
        self.space = space
        self.shape = (space.n_determinants,) * 2
        self.cache_bytes = int(cache_bytes)
        self.cached_bytes = 0
        sc = SlaterCondon(space, engine)
        self.engine = sc.engine
        self._diag = np.fromiter((sc.diagonal(d) for d in space), dtype=float,
                                 count=space.n_determinants)

    def diagonal(self):
        return self._diag.copy()

    def aslinearoperator(self):
        def apply(x):
            return self.matvec(x.reshape(-1))
        return LinearOperator(self.shape, matvec=apply, rmatvec=apply, dtype=self.dtype)
