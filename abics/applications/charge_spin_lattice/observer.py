# ab-Initio Configuration Sampling tool kit (abICS)
"""Observer of the charge/spin lattice model: energy, sum of state charges, number of site pairs without a
parameter; the states of all sites are written to states.N.dat (and minE.states for the lowest energy so far)."""
from __future__ import annotations

import os

from abics.applications.latgas_abinitio_interface.default_observer import DefaultObserver


class ChargeSpinObserver(DefaultObserver):
    def __init__(self, comm, Lreload=False, params={}, write_structure=False):
        super().__init__(comm, Lreload, {})
        self.names = ["energy", "charge_sum", "n_unseen_pairs"]
        self.write_structure = write_structure

    @staticmethod
    def _write(model, config, fname):
        with open(fname, "w") as f:
            for row in model.state_names(config):
                f.write(" ".join(row) + "\n")

    def logfunc(self, calc_state):
        model, config = calc_state.model, calc_state.config
        s = model.states(config)
        energy = model.energy(config)
        if self.minE is None or energy < self.minE:
            self.minE = energy
            with open("minEfi.dat", "a") as f:
                f.write(str(self.minE) + "\n")
            self._write(model, config, "minE.states")
        return (energy, float(model.pm.charge_sum(s)), float(model.pm.n_unseen(s)))

    def writefile(self, calc_state):
        model, config = calc_state.model, calc_state.config
        self._write(model, config, "states.{}.dat".format(self.lprintcount))
        with open("trial_steps.dat", "w") as f:
            f.write("# trial step, proposed, not possible, refused by a constraint, accepted\n")
            for m, st in model.stat.items():
                f.write("{} {} {} {} {}\n".format(m, st["proposed"], st["null"], st["constraint"], st["accepted"]))
        if self.write_structure:
            config.set_latgas()
            config.structure.to(fmt="POSCAR", filename="structure.{}.vasp".format(self.lprintcount))
