# ab-Initio Configuration Sampling tool kit (abICS)
"""Pair model of site states: E = e0 + sum_i eps[s_i] + sum_shells sum_(i<j in shell) J_shell[s_i, s_j].

The parameters come from a JSON file written by a fitting script:

    {"e0": float,
     "states": {name: {"charge": int, "flip": name}, ...},
     "shells": [{"distance": float, "tolerance": float}, ...],
     "site":   {name: eps, ...},
     "pair":   [[shell_index, name_a, name_b, J], ...]}

"flip" names the state with the spin reversed (the state itself if it has no moment). A pair of states that has
no entry for a shell gets J = 0 and is reported as unseen. Pairs are counted once, at the shortest periodic
distance of the two sites.
"""
from __future__ import annotations

import itertools
import json

import numpy as np

from abics.exception import InputError


class PairModel:
    def __init__(self, d: dict):
        try:
            self.e0 = float(d["e0"])
            self.names = sorted(d["states"])
            self.index = {n: i for i, n in enumerate(self.names)}
            self.charge = np.array([int(d["states"][n]["charge"]) for n in self.names])
            self.flip = np.array([self.index[d["states"][n]["flip"]] for n in self.names])
            self.shells = [(float(s["distance"]), float(s["tolerance"])) for s in d["shells"]]
            n = len(self.names)
            self.eps = np.zeros(n)
            for name, e in d["site"].items():
                self.eps[self.index[name]] = float(e)
            self.J = np.zeros((len(self.shells), n, n))
            self.seen = np.zeros((len(self.shells), n, n), dtype=bool)
            for k, a, b, j in d["pair"]:
                ia, ib = self.index[a], self.index[b]
                self.J[k, ia, ib] = self.J[k, ib, ia] = float(j)
                self.seen[k, ia, ib] = self.seen[k, ib, ia] = True
        except (KeyError, ValueError, TypeError, IndexError) as e:
            raise InputError("pair model file: {!r}".format(e))
        if np.any(self.flip[self.flip] != np.arange(n)):
            raise InputError("pair model file: 'flip' must pair the states (flip of flip = the state)")
        self.pairs = None

    @classmethod
    def from_file(cls, fname: str) -> "PairModel":
        with open(fname) as f:
            return cls(json.load(f))

    def set_geometry(self, lattice: np.ndarray, frac_coords: np.ndarray) -> None:
        """List the site pairs of each shell (minimum image) for sites at frac_coords in the cell lattice."""
        d = frac_coords[:, None, :] - frac_coords[None, :, :]
        d -= np.round(d)
        # shortest periodic distance: in a non-orthogonal cell rounding the fractional difference is not
        # enough, so the 27 neighbouring images are compared
        dist = np.min(
            [np.linalg.norm((d + np.array(t)) @ lattice, axis=-1) for t in itertools.product((-1, 0, 1), repeat=3)],
            axis=0,
        )
        iu = np.triu_indices(len(frac_coords), 1)
        self.pairs = []
        for d0, tol in self.shells:
            m = np.abs(dist[iu] - d0) <= tol
            self.pairs.append((iu[0][m], iu[1][m]))
        self.nsites = len(frac_coords)

    def energy(self, s: np.ndarray) -> float:
        """Energy of the configuration given as an array of state indices, one per site."""
        e = self.e0 + self.eps[s].sum()
        for k, (i, j) in enumerate(self.pairs):
            e += self.J[k, s[i], s[j]].sum()
        return float(e)

    def n_unseen(self, s: np.ndarray) -> int:
        """Number of site pairs whose pair of states has no parameter (they contribute zero)."""
        return int(sum((~self.seen[k, s[i], s[j]]).sum() for k, (i, j) in enumerate(self.pairs)))

    def charge_sum(self, s: np.ndarray) -> int:
        return int(self.charge[s].sum())
