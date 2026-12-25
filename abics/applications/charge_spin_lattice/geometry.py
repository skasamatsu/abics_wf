# ab-Initio Configuration Sampling tool kit (abICS)
"""Distances between lattice sites under periodic boundary conditions, and distance shells."""
from __future__ import annotations

import itertools

import numpy as np


def min_image_distances(lattice: np.ndarray, frac_coords: np.ndarray) -> np.ndarray:
    """Matrix of the shortest periodic distances between the sites.

    In a non-orthogonal cell rounding the fractional difference does not give the nearest image, so the 27
    neighbouring images are compared. Valid while the distances of interest are shorter than half the
    shortest cell height.
    """
    lattice = np.asarray(lattice, dtype=float)
    frac_coords = np.asarray(frac_coords, dtype=float)
    d = frac_coords[:, None, :] - frac_coords[None, :, :]
    d -= np.round(d)
    return np.min(
        [np.linalg.norm((d + np.array(t)) @ lattice, axis=-1) for t in itertools.product((-1, 0, 1), repeat=3)],
        axis=0,
    )


def find_shells(dist: np.ndarray, rcut: float, merge_tol: float = 0.02) -> list[tuple[float, int]]:
    """Distance shells up to rcut as (mean distance, number of site pairs); distances closer than merge_tol
    to their neighbour in the sorted list belong to one shell."""
    v = np.sort(dist[np.triu_indices(len(dist), 1)])
    v = v[v <= rcut]
    shells: list[list[float]] = []
    for x in v:
        if shells and x - shells[-1][-1] <= merge_tol:
            shells[-1].append(x)
        else:
            shells.append([x])
    return [(float(np.mean(s)), len(s)) for s in shells]


def shell_pairs(dist: np.ndarray, shells: list[tuple[float, float]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Site pairs (i < j) of each shell given as (distance, tolerance)."""
    iu = np.triu_indices(len(dist), 1)
    out = []
    for d0, tol in shells:
        m = np.abs(dist[iu] - d0) <= tol
        out.append((iu[0][m], iu[1][m]))
    return out
