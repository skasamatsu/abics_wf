# ab-Initio Configuration Sampling tool kit (abICS)
"""Lattice model of charge/spin states: every site of a defect sublattice carries one state (a group of the
sublattice), the energy is a pair model evaluated directly from the states, and the trial steps change states.

Trial steps (chosen with the weights of [sampling.charge_spin.weights]):

flip      one site, chosen among all sites: its state is replaced by the spin-reversed state.
change    one site, chosen among all sites: its state is replaced by another state of its sublattice,
          chosen with equal probability.
exchange  two different sites of one sublattice exchange their states.
transfer  two different sites, chosen among all sites: the first takes a state with its charge lowered by one,
          the second a state with its charge raised by one (each chosen with equal probability among the
          states of its sublattice with that charge). The numbers of candidate states differ between a
          transfer and its reverse; the acceptance is corrected for it (dW).

A trial that cannot be made (no spin-reversed partner in the sublattice, equal states, no state with the
required charge) or that breaks a constraint (charge_sum_allowed, max_unseen_pairs, state_constraint) is rejected, it is not
drawn again. Such trials are returned with dW = NaN, which the samplers count in nfail and never accept.
Unlike DFTLatticeGas, config.structure is not kept up to date during the run; ChargeSpinObserver rebuilds it
when it writes a structure.
"""
from __future__ import annotations

import logging

import numpy as np
import numpy.random as rand

from abics.exception import InputError
from abics.applications.latgas_abinitio_interface.model_setup import DFTLatticeGas

from .pair_model import PairModel
from .params import MOVES, ChargeSpinParams

logger = logging.getLogger("main")
NAN = float("nan")


class ChargeSpinLattice(DFTLatticeGas):
    model_name = "ChargeSpinLattice"

    def __init__(self, pair_model: PairModel, params: ChargeSpinParams):
        super().__init__(None, save_history=False)
        self.pm = pair_model
        self.params = params
        self.moves = [m for m in MOVES if params.weights[m] > 0]
        w = np.array([params.weights[m] for m in self.moves])
        self.move_p = w / w.sum()
        self.allowed_q = None if params.charge_sum_allowed is None else set(params.charge_sum_allowed)
        self.ready = False
        # counters per trial step: proposed, not possible, refused by a constraint, accepted
        self.stat = {m: {"proposed": 0, "null": 0, "constraint": 0, "accepted": 0} for m in MOVES}

    # ---- set-up from the first configuration (the geometry does not change afterwards)
    def _setup(self, config) -> None:
        pm = self.pm
        self.sub = []            # sublattice of each site
        self.idx = []            # index of the site within its sublattice
        coords = []
        self.sub_states = []     # state indices available on each sublattice
        for isub, ds in enumerate(config.defect_sublattices):
            names = [g.name for g in ds.groups if len(g.species) > 0]
            for n in names:
                if n not in pm.index:
                    raise InputError("group {} of [config] is not a state of the pair model".format(n))
            self.sub_states.append(np.array([pm.index[n] for n in names]))
            for i, c in enumerate(ds.site_centers_sc):
                self.sub.append(isub); self.idx.append(i); coords.append(c)
        self.sub = np.array(self.sub); self.idx = np.array(self.idx)
        self.nsites = len(self.sub)
        self.sites_of = [np.where(self.sub == k)[0] for k in range(len(config.defect_sublattices))]
        pm.set_geometry(np.array(config.supercell), np.array(coords))
        # per sublattice: states with a given charge; and whether the flip partner is available
        self.by_charge = []
        for st in self.sub_states:
            d = {}
            for s in st:
                d.setdefault(int(pm.charge[s]), []).append(int(s))
            self.by_charge.append({q: np.array(v) for q, v in d.items()})
        self.has_flip = [set(int(s) for s in st if pm.flip[s] != s and pm.flip[s] in st) for st in self.sub_states]
        self.ready = True

    def states(self, config) -> np.ndarray:
        """State index of every site (sublattice after sublattice)."""
        if not self.ready:
            self._setup(config)
        s = np.empty(self.nsites, dtype=int)
        n = 0
        for ds in config.defect_sublattices:
            for name, _ in ds.latgas_rep:
                if name not in self.pm.index:
                    raise InputError("site without a state of the pair model (group {})".format(name))
                s[n] = self.pm.index[name]; n += 1
        return s

    def state_names(self, config) -> list[list[str]]:
        return [[name for name, _ in ds.latgas_rep] for ds in config.defect_sublattices]

    def _names(self, s) -> list[list[str]]:
        return [[self.pm.names[s[i]] for i in sites] for sites in self.sites_of]

    def allowed(self, s) -> bool:
        if self.allowed_q is not None and self.pm.charge_sum(s) not in self.allowed_q:
            return False
        if self.params.max_unseen_pairs is not None and self.pm.n_unseen(s) > self.params.max_unseen_pairs:
            return False
        if self.params.state_constraint is not None and not self.params.state_constraint(self._names(s)):
            return False
        return True

    # ---- energy
    def _calc_energy(self, config, prep_step=False, post_step=False):
        return self.pm.energy(self.states(config))

    # ---- trial steps: each returns (list of (site, new state), dW) or None if the step cannot be made
    def _try_flip(self, s):
        i = rand.randint(self.nsites)
        if int(s[i]) not in self.has_flip[self.sub[i]]:
            return None
        return [(i, int(self.pm.flip[s[i]]))], 0.0

    def _try_change(self, s):
        i = rand.randint(self.nsites)
        cand = self.sub_states[self.sub[i]]
        cand = cand[cand != s[i]]
        if len(cand) == 0:
            return None
        return [(i, int(cand[rand.randint(len(cand))]))], 0.0

    def _try_exchange_states(self, s):
        i = rand.randint(self.nsites)
        others = self.sites_of[self.sub[i]]
        others = others[others != i]
        if len(others) == 0:
            return None
        j = int(others[rand.randint(len(others))])
        if s[i] == s[j]:
            return None
        return [(i, int(s[j])), (j, int(s[i]))], 0.0

    def _try_transfer(self, s):
        if self.nsites < 2:
            return None
        i = rand.randint(self.nsites)
        j = rand.randint(self.nsites - 1)
        if j >= i:
            j += 1
        qi, qj = int(self.pm.charge[s[i]]), int(self.pm.charge[s[j]])
        bi, bj = self.by_charge[self.sub[i]], self.by_charge[self.sub[j]]
        ci, cj = bi.get(qi - 1), bj.get(qj + 1)
        if ci is None or cj is None:
            return None
        ni, nj = int(ci[rand.randint(len(ci))]), int(cj[rand.randint(len(cj))])
        # forward: 1 / (len(ci) len(cj)); reverse (j gains, i loses): 1 / (n states of i with charge qi) / (same for j)
        dW = np.log(len(ci) * len(cj)) - np.log(len(bi[qi]) * len(bj[qj]))
        return [(i, ni), (j, nj)], float(dW)

    def trialstep(self, config, energy_now, prep_step=False, post_step=False):
        s = self.states(config)
        move = self.moves[rand.choice(len(self.moves), p=self.move_p)]
        st = self.stat[move]; st["proposed"] += 1
        trial = {"flip": self._try_flip, "change": self._try_change, "exchange": self._try_exchange_states,
                 "transfer": self._try_transfer}[move](s)
        if trial is None:
            st["null"] += 1
            return (None, energy_now, move), 0.0, NAN
        changes, dW = trial
        s_new = s.copy()
        for i, n in changes:
            s_new[i] = n
        if not self.allowed(s_new):
            st["constraint"] += 1
            return (None, energy_now, move), 0.0, NAN
        e_new = self.pm.energy(s_new)
        dconfig = ([(int(self.sub[i]), int(self.idx[i]), self.pm.names[n]) for i, n in changes], e_new, move)
        return dconfig, e_new - energy_now, dW

    def newconfig(self, config, dconfig):
        changes, e_new, move = dconfig
        if changes is not None:
            for isub, i, name in changes:
                config.defect_sublattices[isub].latgas_rep[i][0] = name
            config.energy = config.internal_energy = e_new
            self.stat[move]["accepted"] += 1
        return config

    def set_states(self, config, names: list[str]) -> None:
        """Set the state of every site from a flat list of names (sublattice after sublattice)."""
        if not self.ready:
            self._setup(config)
        if len(names) != self.nsites:
            raise InputError("init_states: {} states given for {} sites".format(len(names), self.nsites))
        for k, n in enumerate(names):
            if n not in self.pm.index or self.pm.index[n] not in self.sub_states[self.sub[k]]:
                raise InputError("init_states: state {} (site {}) is not a group of its sublattice".format(n, k + 1))
            config.defect_sublattices[self.sub[k]].latgas_rep[self.idx[k]] = [n, 0]
        config.energy = config.internal_energy = None
