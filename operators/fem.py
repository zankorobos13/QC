"""Mapped tensor-product continuous nodal FEM with diagonal quadrature mass.

Interior elements use Legendre--Gauss--Lobatto interpolation; the first
half-element uses parity-adapted polynomials at strictly positive nodes.
The outer Dirichlet node is eliminated. Stiffness is integrated independently
of mass lumping, so this is not a finite-difference stencil.
"""
from functools import lru_cache
import numpy as np
from numpy.polynomial import Polynomial, Legendre
from numpy.polynomial.legendre import leggauss
from scipy import sparse as sp


@lru_cache(maxsize=32)
def lobatto(p):
    x = np.r_[-1., Legendre.basis(p).deriv().roots(), 1.]
    w = 2 / (p * (p + 1) * Legendre.basis(p)(x)**2)
    return x, w


def cardinal(nodes):
    out = []
    for i, x in enumerate(nodes):
        a = Polynomial.fromroots(np.delete(nodes, i))
        out.append(a / a(x))
    return out


def boundary_shapes(nodes, power):
    # Coordinate x=t/right in [0,1]. Basis x^power P_i(x^2).
    shapes = []
    for x, p in zip(nodes, cardinal(nodes**2)):
        coeffs = np.zeros(power + 2 * len(p.coef) - 1)
        coeffs[power::2] = p.coef
        shapes.append(Polynomial(coeffs) / x**power)
    return shapes


def setup_axis(axis, order, map_fn):
    """N positive independent nodal DOFs, no zero-weight axis node."""
    p = order
    nfirst = 3 if p == 4 else 2
    remaining = axis.n - nfirst + 1  # outer endpoint excluded
    degrees = [p] * (remaining // p)
    rem = remaining % p
    if rem == 1 and degrees:
        degrees[-1] += 1
    elif rem:
        degrees.append(rem)
    first_length = nfirst - 0.5
    scale = axis.tmax / (first_length + sum(degrees))
    right = first_length * scale
    first_nodes = lobatto(2*nfirst-1)[0][nfirst:]
    nodes = list(right * first_nodes)
    weights = np.zeros(axis.n + 1)
    # Integrate the even cardinal functions against the half-domain measure.
    # This avoids using GLL quadrature across the |rho| cusp of the reflected
    # cylindrical measure. The same positive weights serve both parities.
    xg, wg = leggauss(24)
    u = (xg + 1)/2
    x, j = map_fn(right*u)
    mu = j * (x if axis.radial else 1)
    for i, f in enumerate(boundary_shapes(first_nodes, 0)):
        weights[i] += np.dot(wg, f(u)*mu) * right/2
    elements = [(0., right, np.arange(nfirst), first_nodes, True)]
    for degree in degrees:
        left = right
        right = left + degree*scale
        if len(elements) == len(degrees):
            right = axis.tmax
        xi, wi = lobatto(degree)
        tt = left + (xi+1)*(right-left)/2
        start = len(nodes)-1
        idx = np.arange(start, start+degree+1)
        nodes.extend(tt[1:])
        x, j = map_fn(tt)
        weights[idx] += wi*(right-left)/2 * j * (x if axis.radial else 1)
        elements.append((left, right, idx, xi, False))
    assert len(nodes) == axis.n+1
    axis.t = np.asarray(nodes[:-1])
    axis.x, axis.j = map_fn(axis.t)
    axis.w = weights[:-1]
    if np.any(axis.w <= 0):
        raise ValueError('nonpositive FEM nodal weights')
    axis.elements = elements
    axis.map_fn = map_fn
    tf = np.r_[0., (axis.t[:-1]+axis.t[1:])/2, axis.tmax]
    axis.faces, axis.jf = map_fn(tf)


def axis_stiffness(axis, parity, m=0):
    """Assemble the derivative and (radial only) centrifugal weak forms."""
    rows, cols, values = [], [], []
    # At rho=0 use r^|m| regularity up to the lowest nonzero power of
    # the correct parity; this also makes the centrifugal form integrable.
    power = 1 if parity == -1 else (2 if axis.radial and m else 0)
    for left, right, idx, nodes, first in axis.elements:
        xg, wg = leggauss(24)
        half = (right-left)/2
        t = left + half*(xg+1)
        r, jac = axis.map_fn(t)
        if first:
            polys = boundary_shapes(nodes, power)
            arg = (xg+1)/2
            inv_scale = 1/right
        else:
            polys = cardinal(nodes)
            arg = xg
            inv_scale = 1/half
        N = np.array([f(arg) for f in polys])
        D = np.array([f.deriv()(arg)*inv_scale for f in polys])
        metric = (r if axis.radial else 1)/jac
        K = (D * (wg*half*metric)) @ D.T
        if axis.radial and m:
            K += (N * (wg*half*jac*m*m/r)) @ N.T
        keep = idx < axis.n
        ix = idx[keep]
        rows.extend(np.repeat(ix, len(ix)))
        cols.extend(np.tile(ix, len(ix)))
        values.extend(K[np.ix_(keep, keep)].ravel())
    A = sp.coo_matrix((values, (rows, cols)), shape=(axis.n, axis.n)).tocsc()
    return (A+A.T)*0.5


def build_laplacian(grid, m, parity=1):
    if parity not in (-1, 1):
        raise ValueError('parity must be +/-1')
    ar = axis_stiffness(grid.r, (-1)**abs(m), abs(m))
    az = axis_stiffness(grid.z, parity)
    wr = sp.diags(1/np.sqrt(grid.r.w))
    wz = sp.diags(1/np.sqrt(grid.z.w))
    return (sp.kron(wr@ar@wr, sp.eye(grid.z.n)) +
            sp.kron(sp.eye(grid.r.n), wz@az@wz)).tocsc()


def nuclear_matrix(grid, m, parity):
    """Galerkin matrix of 1/r; Duffy quadrature for the nuclear corner."""
    key = (abs(m), parity)
    if not hasattr(grid, '_nuclear'):
        grid._nuclear = {}
    if key in grid._nuclear:
        return grid._nuclear[key]
    xg, wg = leggauss(12)
    u = (xg+1)/2
    wg = wg/2
    X,Y = np.meshgrid(u,u,indexing='ij')
    W = np.outer(wg,wg).ravel()
    X,Y = X.ravel(),Y.ravel()
    rows,cols,data=[],[],[]
    def basis(e, x, power):
        _,_,_,nodes,first=e
        p = boundary_shapes(nodes,power) if first else cardinal(nodes)
        return np.array([a(x if first else 2*x-1) for a in p])
    rp = 1 if abs(m)%2 else (2 if m else 0)
    zp = int(parity==-1)
    for er in grid.r.elements:
        for ez in grid.z.elements:
            r0,r1,ri,_,rf = er
            z0,z1,zi,_,zf = ez
            if rf and zf:
                qr = np.r_[X,X*Y]
                qz = np.r_[X*Y,X]
                qw = np.tile(W*X,2)
            else:
                qr,qz,qw=X,Y,W
            r,jr=grid.r.map_fn(r0+(r1-r0)*qr)
            z,jz=grid.z.map_fn(z0+(z1-z0)*qz)
            weight=qw*(r1-r0)*(z1-z0)*jr*jz*r/np.hypot(r,z)
            br=basis(er,qr,rp)
            bz=basis(ez,qz,zp)
            N=(br[:,None,:]*bz[None,:,:]).reshape(len(ri)*len(zi),-1)
            keep=(ri[:,None]<grid.r.n)&(zi[None,:]<grid.z.n)
            idx=(ri[:,None]*grid.z.n+zi[None,:])[keep]
            N=N[keep.ravel()]
            K=(N*weight)@N.T
            rows.extend(np.repeat(idx,len(idx)))
            cols.extend(np.tile(idx,len(idx)))
            data.extend(K.ravel())
    A=sp.coo_matrix((data,(rows,cols)),shape=(grid.size,grid.size)).tocsc()
    d=sp.diags(1/grid.sqrtw)
    A=d@((A+A.T)*0.5)@d
    grid._nuclear[key]=A
    return A
