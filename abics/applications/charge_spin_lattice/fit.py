# ab-Initio Configuration Sampling tool kit (abICS)
"""Fit of the pair model (pair_model.PairModel) to energies of configurations given as state labels.

E = e0 + sum_i eps[state_i] + sum_shells sum_(i<j in shell) J_shell[state_i, state_j], linear in the parameters
and fitted by ridge regression. The model is symmetric under a global spin flip by construction: the features
of a configuration are averaged with those of its flipped copy, the site term depends on the state without
its spin direction, and J of a pair equals J of the flipped pair.
"""
from __future__ import annotations

import collections

import numpy as np

from .geometry import min_image_distances, shell_pairs
from .labels import flip_label, label_charge, state_key


def _features(config, pairs) -> collections.Counter:
    c: collections.Counter = collections.Counter(("s", state_key(x)) for x in config)
    for k, (ii, jj) in enumerate(pairs):
        for a, b in zip(ii, jj):
            c[("p", k) + tuple(sorted((config[a], config[b])))] += 1
    return c


class PairFit:
    """Design matrix of the pair model for a list of configurations (lists of labels, one per site)."""

    def __init__(self, lattice, frac_coords, shells: list[tuple[float, float]]):
        self.shells = [(float(d), float(t)) for d, t in shells]
        self.pairs = shell_pairs(min_image_distances(lattice, frac_coords), self.shells)
        self.index: dict[tuple, int] = {}

    def counts(self, configs):
        """Feature counts of each configuration and of its spin-flipped copy."""
        return [(_features(c, self.pairs), _features([flip_label(x) for x in c], self.pairs)) for c in configs]

    def add_features(self, counts) -> None:
        for pair in counts:
            for c in pair:
                for k in c:
                    self.index.setdefault(k, len(self.index))

    def matrix(self, counts) -> tuple[np.ndarray, np.ndarray]:
        """Design matrix, and per configuration the number of site pairs whose feature is not in the fit."""
        X = np.zeros((len(counts), len(self.index)))
        unseen = np.zeros(len(counts), dtype=int)
        for i, (a, b) in enumerate(counts):
            unseen[i] = sum(v for k, v in a.items() if k not in self.index)
            for c in (a, b):
                for k, v in c.items():
                    if k in self.index:
                        X[i, self.index[k]] += v / 2
        return X, unseen


def ridge(X: np.ndarray, y: np.ndarray, lam: float, weights=None) -> tuple[float, np.ndarray]:
    """Offset (weighted mean of y) and coefficients of the ridge fit of y - offset."""
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    m = float(np.average(y, weights=w))
    A = X * w[:, None]
    return m, np.linalg.solve(X.T @ A + lam * np.eye(X.shape[1]), A.T @ (y - m))


def fit_pair_model(configs, energies, lattice, frac_coords, shells, lam: float = 0.1, weights=None, comment: str = "") -> dict:
    """Pair model in the format read by PairModel, fitted to the energies of the configurations.

    configs: list of configurations, each a list of state labels in the order of frac_coords.
    shells: list of (distance, tolerance). States that occur only as the flipped partner of a state in the
    data are included, so that the model is closed under the spin flip.
    """
    energies = np.asarray(energies, dtype=float)
    pf = PairFit(lattice, frac_coords, shells)
    counts = pf.counts(configs)
    pf.add_features(counts)
    X, _ = pf.matrix(counts)
    e0, w = ridge(X, energies, lam, weights)
    states = sorted({x for c in configs for x in c} | {flip_label(x) for c in configs for x in c})

    def flipped(k):
        return ("p", k[1]) + tuple(sorted((flip_label(k[2]), flip_label(k[3]))))

    pair = [
        [k[1], k[2], k[3], float((w[pf.index[k]] + w[pf.index[flipped(k)]]) / 2)]
        for k in sorted(k for k in pf.index if k[0] == "p")
    ]
    return {
        "e0": e0,
        "comment": comment or "pair model fitted on {} configurations, ridge {}".format(len(configs), lam),
        "states": {x: {"charge": label_charge(x), "flip": flip_label(x)} for x in states},
        "shells": [{"distance": d, "tolerance": t} for d, t in pf.shells],
        "site": {x: float(w[pf.index[("s", state_key(x))]]) for x in states if ("s", state_key(x)) in pf.index},
        "pair": pair,
    }


def cross_validate(configs, energies, lattice, frac_coords, shells, folds, lam: float = 0.1, weights=None) -> np.ndarray:
    """Held-out predictions: every configuration is predicted by a fit that excludes its fold (folds = one
    integer per configuration). Features that occur only in the held-out fold contribute zero."""
    energies = np.asarray(energies, dtype=float)
    folds = np.asarray(folds)
    w = np.ones(len(energies)) if weights is None else np.asarray(weights, dtype=float)
    base = PairFit(lattice, frac_coords, shells)
    counts = base.counts(configs)
    out = np.zeros(len(energies))
    for f in np.unique(folds):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        pf = PairFit.__new__(PairFit)
        pf.shells, pf.pairs, pf.index = base.shells, base.pairs, {}
        pf.add_features([counts[i] for i in tr])
        Xtr, _ = pf.matrix([counts[i] for i in tr])
        Xte, _ = pf.matrix([counts[i] for i in te])
        e0, coef = ridge(Xtr, energies[tr], lam, w[tr])
        out[te] = Xte @ coef + e0
    return out
