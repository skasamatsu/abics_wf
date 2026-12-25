# ab-Initio Configuration Sampling tool kit (abICS)
"""abics_charge_spin: replica exchange Monte Carlo of the charge/spin lattice model
(abics.applications.charge_spin_lattice). Input: the usual [config] and [sampling] (RXMC parameters) sections
and [sampling.charge_spin]; no [sampling.solver] is needed, the energy is the pair model of model_file."""
from __future__ import annotations

import datetime
import logging
import sys

import toml
from scipy import constants

import abics.loggers as loggers
from abics import __version__
from abics.applications.charge_spin_lattice.model_setup import ChargeSpinLattice
from abics.applications.charge_spin_lattice.observer import ChargeSpinObserver
from abics.applications.charge_spin_lattice.pair_model import PairModel
from abics.applications.charge_spin_lattice.params import ChargeSpinParams
from abics.applications.latgas_abinitio_interface.defect import DFTConfigParams, defect_config
from abics.exception import InputError
from abics.sampling.mc import CanonicalMonteCarlo
from abics.sampling.mc_mpi import RX_MPI_init
from abics.sampling.rxmc import RXParams, TemperatureRX_MPI

logger = logging.getLogger("main")


def main_charge_spin(params_root):
    params_sampling = params_root.get("sampling")
    if not params_sampling:
        raise InputError("sampling section is missing in parameters")
    if params_sampling.get("sampler", "RXMC") != "RXMC":
        raise InputError("abics_charge_spin supports sampler = 'RXMC' only")
    rxparams = RXParams.from_dict(params_sampling)
    csparams = ChargeSpinParams.from_dict(params_sampling.get("charge_spin"))
    comm, commEnsemble, commAll = RX_MPI_init(rxparams.nreplicas, rxparams.seed, 1)
    kB = constants.value("Boltzmann constant in eV/K")

    model = ChargeSpinLattice(PairModel.from_file(csparams.model_file), csparams)
    config = defect_config(DFTConfigParams.from_dict(params_root["config"]))
    if csparams.init_states is not None:
        with open(csparams.init_states) as f:
            model.set_states(config, f.read().split())
    if not model.allowed(model.states(config)):
        raise InputError("the initial configuration breaks charge_sum_allowed, max_unseen_pairs or state_constraint; give init_states")
    logger.info("-Initial energy {:.6f}, charge sum {}".format(model.energy(config), model.pm.charge_sum(model.states(config))))

    observer = ChargeSpinObserver(comm, rxparams.reload, write_structure=params_root.get("observer", {}).get("write_structure", False))
    calc = TemperatureRX_MPI(comm, CanonicalMonteCarlo, model, [config] * rxparams.nreplicas, rxparams.kTs,
                             write_node=(commEnsemble.Get_rank() == 0), T2E=kB)
    if rxparams.reload:
        logger.info("-Reloading from previous calculation")
        calc.reload()
    logger.info("-Starting RXMC calculation with {} replicas".format(rxparams.nreplicas))
    calc.run(rxparams.nsteps, rxparams.RXtrial_frequency, sample_frequency=rxparams.sample_frequency,
             print_frequency=rxparams.print_frequency, observer=observer, subdirs=True, throw_out=rxparams.throw_out)
    logger.info("--Sampling completed sucessfully.")
    logger.info("Exiting normally on {}\n".format(datetime.datetime.now()))


def main():
    tomlfile = sys.argv[1] if len(sys.argv) > 1 else "input.toml"
    params = toml.load(tomlfile)
    loggers.set_log_handles(app_name="charge_spin", level=logging.INFO, logfile_path=None, logfile_mode="master",
                            params=params.get("log", {}))
    logger.info(f"Running abics_charge_spin (abICS v{__version__}) on {datetime.datetime.now()}")
    logger.info("-Reading input from: {}".format(tomlfile))
    main_charge_spin(params)


if __name__ == "__main__":
    main()
