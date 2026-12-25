# ab-Initio Configuration Sampling tool kit (abICS)
"""Input of the charge/spin lattice model: the [sampling.charge_spin] table."""
from __future__ import annotations

import importlib

from abics.exception import InputError

MOVES = ("flip", "change", "exchange", "transfer")


class ChargeSpinParams:
    """
    model_file        : JSON file of the pair model (see pair_model.py)
    weights           : table with the relative frequency of the trial steps flip, change, exchange, transfer
                        (default 1 each; 0 switches a step off)
    charge_sum_allowed: list of allowed values of the sum of the state charges over all sites; a trial that
                        leaves it is rejected. Default: no restriction.
    state_constraint  : "module.function"; the function receives a list (one entry per defect sublattice) of
                        lists of state names and returns True if the configuration is allowed. A trial for
                        which it returns False is rejected. Default: none.
    max_unseen_pairs  : largest allowed number of site pairs whose pair of states has no parameter in the pair
                        model (such pairs contribute zero energy). A trial that exceeds it is rejected.
                        0 keeps the sampling inside what the model was fitted on. Default: no restriction.
    init_states       : text file with the initial state name of every site, whitespace separated, sublattice
                        after sublattice in the order of the coordinates in [config]. Default: the
                        configuration that [config] sets up.
    """

    def __init__(self):
        self.model_file = None
        self.weights = {m: 1.0 for m in MOVES}
        self.charge_sum_allowed = None
        self.state_constraint = None
        self.max_unseen_pairs = None
        self.init_states = None

    @classmethod
    def from_dict(cls, d) -> "ChargeSpinParams":
        if d is None:
            raise InputError("[sampling.charge_spin] is missing")
        known = {"model_file", "weights", "charge_sum_allowed", "state_constraint", "max_unseen_pairs", "init_states"}
        if set(d) - known:
            raise InputError("[sampling.charge_spin]: unknown keys {}".format(sorted(set(d) - known)))
        p = cls()
        if "model_file" not in d:
            raise InputError("[sampling.charge_spin]: model_file is required")
        p.model_file = d["model_file"]
        w = d.get("weights", {})
        if set(w) - set(MOVES):
            raise InputError("[sampling.charge_spin.weights]: unknown trial steps {}".format(sorted(set(w) - set(MOVES))))
        for m in w:
            if not isinstance(w[m], (int, float)) or isinstance(w[m], bool) or w[m] < 0:
                raise InputError("[sampling.charge_spin.weights]: {} must be a number >= 0".format(m))
            p.weights[m] = float(w[m])
        if sum(p.weights.values()) <= 0:
            raise InputError("[sampling.charge_spin.weights]: all weights are zero")
        q = d.get("charge_sum_allowed")
        if q is not None:
            if not isinstance(q, list) or not q or not all(isinstance(x, int) and not isinstance(x, bool) for x in q):
                raise InputError("[sampling.charge_spin]: charge_sum_allowed must be a list of integers")
            p.charge_sum_allowed = sorted(set(q))
        c = d.get("state_constraint")
        if c is not None:
            try:
                mod, fn = c.rsplit(".", 1)
                p.state_constraint = getattr(importlib.import_module(mod), fn)
            except Exception as e:
                raise InputError("[sampling.charge_spin]: state_constraint {!r} could not be loaded: {!r}".format(c, e))
        u = d.get("max_unseen_pairs")
        if u is not None:
            if not isinstance(u, int) or isinstance(u, bool) or u < 0:
                raise InputError("[sampling.charge_spin]: max_unseen_pairs must be an integer >= 0")
            p.max_unseen_pairs = u
        p.init_states = d.get("init_states")
        return p
