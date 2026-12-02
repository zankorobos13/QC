"""Coulomb matrix elements in the physicist convention <pq|1/r12|rs>."""
import numpy as np


def allowed_transition(a, b, c, d):
    """Spin, axial angular momentum and z parity conservation."""
    return (a.sector.spin == c.sector.spin and b.sector.spin == d.sector.spin
            and a.sector.m + b.sector.m == c.sector.m + d.sector.m
            and a.sector.parity * b.sector.parity == c.sector.parity * d.sector.parity)


def transition_potential(poisson, a, b):
    """Potential for the transition density u_a^* u_b."""
    return poisson.pair(a.q, b.q, abs(a.sector.m - b.sector.m),
                        a.sector.parity * b.sector.parity)


def contract_potential(a, c, potential):
    """Weighted-grid contraction with the transition potential (real q)."""
    return float(np.dot(a.q * c.q, potential))
