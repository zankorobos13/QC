"""Vectorized Coulomb tensor construction for real FEM radial orbitals.

This implementation evaluates all pair-pair integrals in element chunks,
using dense matrix products over Gauss points. It avoids repeatedly
interpolating the same orbital pair for every individual four-index integral.
"""
from __future__ import annotations

import numpy as np

from integrals.poisson import (
    _get_poisson_factorization,
    _mesh_quadrature_data,
    _solve_factorized,
    _transition_charge,
    assemble_poisson_rhs_from_orbitals,
)


def build_coulomb_tensor_fast(
    basis,
    psi_arr,
    rho_nodes,
    z_nodes,
    quadrature_order=8,
    chunk_elements=256,
    symmetry_tolerance=1e-10,
):
    m_values = np.asarray(basis.m_values, dtype=int)
    psi = np.asarray(psi_arr)
    n_orb = basis.n_orbitals
    expected = (n_orb, len(rho_nodes), len(z_nodes))
    if psi.shape != expected:
        raise ValueError(f"Expected psi_arr shape {expected}, got {psi.shape}")
    if np.max(np.abs(np.imag(psi))) > symmetry_tolerance:
        raise ValueError("Fast tensor builder currently requires real radial orbitals")
    psi = np.asarray(psi.real, dtype=np.float64)
    if chunk_elements < 1:
        raise ValueError("chunk_elements must be positive")

    pairs = [(p, r) for p in range(n_orb) for r in range(p, n_orb)]
    n_pairs = len(pairs)
    # One Poisson potential for every unordered orbital transition pair.
    # Use the same symmetric boundary map as direct FEM-UHF:
    # homogeneous Dirichlet Green operator plus Q/Rb for k=0.
    potentials = np.empty((n_pairs, len(rho_nodes), len(z_nodes)), dtype=np.float64)
    n_total = len(rho_nodes) * len(z_nodes)
    boundary_radius = float(min(rho_nodes[-1], abs(z_nodes[0]), abs(z_nodes[-1])))
    for a, (p, r) in enumerate(pairs):
        k = abs(int(m_values[p] - m_values[r]))
        lu, _, free, _ = _get_poisson_factorization(
            rho_nodes, z_nodes, k, quadrature_order
        )
        rhs = assemble_poisson_rhs_from_orbitals(
            psi[p], psi[r], rho_nodes, z_nodes, free, quadrature_order
        )
        coeff = _solve_factorized(lu, rhs)
        potential = np.zeros(n_total, dtype=np.float64)
        potential[free] = np.asarray(coeff, dtype=np.float64)
        potential = potential.reshape(len(rho_nodes), len(z_nodes))
        if k == 0:
            charge = _transition_charge(
                psi[p], psi[r], rho_nodes, z_nodes, quadrature_order
            )
            potential += float(np.real(charge)) / boundary_radius
        potentials[a] = potential

    mesh = _mesh_quadrature_data(rho_nodes, z_nodes, quadrature_order)
    nodes = mesh["nodes"]
    Nq = mesh["shape_values"]
    Wq = mesh["quadrature_weights"].T  # (n_elements, n_quad)
    psi_flat = psi.reshape(n_orb, -1)
    pot_flat = potentials.reshape(n_pairs, -1)
    pair_integrals = np.zeros((n_pairs, n_pairs), dtype=np.float64)

    for start in range(0, len(nodes), chunk_elements):
        stop = min(start + chunk_elements, len(nodes))
        node_chunk = nodes[start:stop]
        weights = Wq[start:stop]

        local_psi = psi_flat[:, node_chunk]  # (n_orb, n_elem, 4)
        psi_q = np.einsum("nej,qj->neq", local_psi, Nq, optimize=True)
        pair_q = np.stack([psi_q[p] * psi_q[r] for p, r in pairs], axis=0)

        local_pot = pot_flat[:, node_chunk]
        pot_q = np.einsum("nej,qj->neq", local_pot, Nq, optimize=True)

        left = pair_q.reshape(n_pairs, -1)
        right = (pot_q * weights[None, :, :]).reshape(n_pairs, -1)
        pair_integrals += left @ right.T

    # The Coulomb Green operator is self-adjoint within each angular
    # channel k=|m_p-m_r|. Symmetrize only same-k blocks; cross-channel
    # entries are not physical two-electron integrals and are never used.
    pair_k = np.asarray([abs(int(m_values[p] - m_values[r])) for p, r in pairs])
    for k in np.unique(pair_k):
        indices = np.flatnonzero(pair_k == k)
        block = pair_integrals[np.ix_(indices, indices)]
        pair_integrals[np.ix_(indices, indices)] = 0.5 * (block + block.T)

    g = np.zeros((n_orb, n_orb, n_orb, n_orb), dtype=np.float64)
    for ia, (p, r) in enumerate(pairs):
        delta_pr = int(m_values[p] - m_values[r])
        for ib, (q, s) in enumerate(pairs):
            if delta_pr + int(m_values[q] - m_values[s]) != 0:
                if delta_pr + int(m_values[s] - m_values[q]) != 0:
                    continue
                q0, s0 = s, q
            else:
                q0, s0 = q, s
            value = pair_integrals[ia, ib]
            if delta_pr == 0:
                permutations = (
                    (p, q0, r, s0), (r, q0, p, s0),
                    (p, s0, r, q0), (r, s0, p, q0),
                    (q0, p, s0, r), (q0, r, s0, p),
                    (s0, p, q0, r), (s0, r, q0, p),
                )
            else:
                permutations = (
                    (p, q0, r, s0), (q0, p, s0, r),
                    (r, s0, p, q0), (s0, r, q0, p),
                )
            for index in permutations:
                g[index] = value
    return g
