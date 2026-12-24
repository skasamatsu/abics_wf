# ab-Initio Configuration Sampling tool kit (abICS)
# Copyright (C) 2019- The University of Tokyo
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see http://www.gnu.org/licenses/.

from itertools import product
import sys
import os
import copy

import numpy as np
import numpy.random as rand

# from mpi4py import MPI

from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher, FrameworkComparator
import pymatgen.analysis.structure_analyzer as analy
from pymatgen.analysis.local_env import CutOffDictNN

from abics.exception import InputError
from abics.mc import Model
from abics.util import read_vector, read_matrix, read_tensor

from . import unchanged

import logging
logger = logging.getLogger("main")


def gauss(x, x0, sigma):
    """
    Gaussian function


    Parameters
    ----------
    x: float
        The position
    x0: float
        The position of the center of the peak
    sigma: float
        The standard deviation
    Returns
    -------
        value: float
    """
    return (
        1.0
        / (np.sqrt(2.0 * np.pi) * sigma)
        * np.exp(-np.power((x - x0) / sigma, 2.0) / 2.0)
    )


def match_id(lst, obj):
    """
    Return the index list of lst which matches obj.

    Parameters
    ----------
    lst: list
    obj: object

    Returns
    -------
        The index list of lst which matches obj.
    """
    mapping = []
    for i in range(len(lst)):
        if lst[i] == obj:
            mapping.append(i)
    return mapping


def nomatch_id(lst, obj):
    """
    Return the index list of lst which does not match obj.

    Parameters
    ----------
    lst: list
    obj: object

    Returns
    -------
        The index list of lst which does not match obj.
    """
    mapping = []
    for i in range(len(lst)):
        if lst[i] != obj:
            mapping.append(i)
    return mapping


def match_latgas_group(latgas_rep, group):
    """
    Return the index list of latgas_rep which matches group.name.

    Parameters
    ----------
    latgas_rep: list
    group: object
        Notes: the group must have name
    Returns
    -------
        The index list of latgas_rep which matches group.name.
    """
    mapping = []
    for i in range(len(latgas_rep)):
        if latgas_rep[i][0] == group.name:
            mapping.append(i)
    return mapping


def perturb_structure(st: Structure, distance: float) -> None:
    """
    Perform random perturbation of the atomic coordinates.
    All atoms will be moved at the same distance.

    Which components will be perturbed is specified by a boolean array stored as st.site_properties["seldyn"].
    If not stored, all the components will be perturbed.
    Argument st will be mutated.

    Parameters
    ----------
    st: Structure
    distance: float
        strength of perturb
    """
    N = st.num_sites
    seldyn = np.array(st.site_properties.get("seldyn", np.ones((N, 3))), dtype=np.float64)
    assert seldyn.shape == (N, 3)
    seldyn *= rand.randn(N, 3)
    for i in range(N):
        r = seldyn[i, :]
        norm = np.linalg.norm(r)
        if norm != 0.0:
            st.sites[i].coords += seldyn[i, :] / norm * distance


DEFAULT_PERTURB_SPECIES = ("Ni", "Mn", "Co", "Fe", "Ti", "Nb")
# spinflip and setstate need a VASP build with occupation matrix control, so they are
# off by default
DEFAULT_TRIAL_WEIGHTS = {"perturb": 1.0, "moveinout": 1.0, "spinflip": 0.0, "setstate": 0.0}


def state_candidates(pool, current, same_tol, spin="random"):
    """
    Occupation matrices that a "setstate" trial may impose on one atom

    Parameters
    ----------
    pool: list of (label, matrices)
        Preset states of the species; matrices is [majority spin, minority spin]
    current: array_like or None
        Present matrices of the atom, [spin 1, spin 2]
    same_tol: float
        A preset is left out if no element differs from the present matrices by more
        than this (the measure used to recognize unchanged trials)
    spin: str
        "random": the majority spin may be either spin component;
        "keep": it is the present majority spin component

    Returns
    -------
    candidates: list of (label, majority spin component (1 or 2), [spin 1, spin 2])
    """
    current = None if current is None else np.asarray(current, dtype=float)
    orientations = (1, 2)
    if spin == "keep" and current is not None:
        orientations = (1,) if np.trace(current[0]) >= np.trace(current[1]) else (2,)
    candidates = []
    for label, matrices in pool:
        matrices = np.asarray(matrices, dtype=float)
        for majority in orientations:
            m = matrices if majority == 1 else matrices[::-1]
            if current is not None:
                if m.shape != current.shape:
                    continue
                if np.abs(m - current).max() <= same_tol:
                    continue
            candidates.append((label, majority, m))
    return candidates


def nearest_state(pool, matrices):
    """(label, majority spin component, largest element difference) of the preset
    closest to matrices; None if there is none of the same size"""
    best = None
    for label, majority, m in state_candidates(pool, None, 0.0):
        if m.shape != np.shape(matrices):
            continue
        diff = float(np.abs(m - np.asarray(matrices, dtype=float)).max())
        if best is None or diff < best[2]:
            best = (label, majority, diff)
    return best


class dft_spinQA(Model):
    """
    This class defines the DFT spin quasi-annealing  model
    """

    model_name = "dft_latgas"

    def __init__(
        self,
        abinitio_run,
        perturb_distance=0.5,
        moveinout_distance=0.5,
        perturb_species=None,
        trial_weights=None,
        read_run_status=False,
        reject_unchanged=None,
        occupation_pool=None,
        constrained_algo="Normal",
        release_algo="Normal",
        constrained_incar=None,
    ):
        """

        Parameters
        ----------
        abinitio_run: runner object
            Runner (manager) of external solver program
        perturb_distance: float
            Displacement length of the "perturb" trial step
        moveinout_distance: float
            Displacement length of the "moveinout" trial step
        perturb_species: list of str
            Species from which the central atom of a trial step is chosen
        trial_weights: dict
            Relative weights of the trial types
            ("perturb", "moveinout", "spinflip")
        read_run_status: bool
            Summarize each finished solver run in last_run_status (for logging only)
        reject_unchanged: dict
            Reject trials whose charge/spin state is unchanged without completing
            their relaxation (moment_tol, occupation_tol, min_ionic_steps); None: off
        occupation_pool: dict
            Preset occupation matrices of the "setstate" trial step:
            "states" ({species: [(label, [majority spin, minority spin]), ...]}),
            "same_tol", "spin" (see state_candidates)
        """
        self.matcher = StructureMatcher(primitive_cell=False, allow_subset=False)
        self.abinitio_run = abinitio_run
        self.perturb_distance = perturb_distance
        if perturb_species is None:
            perturb_species = list(DEFAULT_PERTURB_SPECIES)
        self.perturb_species = list(perturb_species)
        if trial_weights is None:
            trial_weights = DEFAULT_TRIAL_WEIGHTS
        w_all = {k: float(v) for k, v in trial_weights.items()}
        wmax = max(w_all.values(), default=0.0)
        if not wmax > 0.0:
            raise InputError("trial_weights must contain a positive weight")
        # Trial types whose weight is negligible relative to the largest one
        # are removed from the set of active trial types.
        active = {k: v for k, v in w_all.items() if v > 1e-12 * wmax}
        self.trial_types = list(active.keys())
        w = np.array(list(active.values()))
        self.trial_probs = w / w.sum()
        # Onsite matrices are needed (and read from OUTCAR) only for spin flips
        self.use_onsite_matrices = "spinflip" in self.trial_types
        self.moveinout_distance = moveinout_distance
        self.NNanalyzer = CutOffDictNN.from_preset("vesta_2019")
        # For logging only; never used in the sampling itself
        self.read_run_status = read_run_status
        self.last_run_status = {}
        self.last_trial = None
        self.reject_unchanged = reject_unchanged
        self.occupation_pool = occupation_pool
        # ALGO of the two runs of a "spinflip" or "setstate" trial: with the occupation
        # matrices imposed, and after the constraint is released
        self.constrained_algo = constrained_algo
        self.release_algo = release_algo
        # INCAR tags of the run with the imposed matrices only (dict); others as in the base INCAR
        self.constrained_incar = dict(constrained_incar or {})
        if "setstate" in self.trial_types and not (occupation_pool or {}).get("states"):
            raise InputError('"setstate" trials need [sampling.spinQA.occupation_pool]')
        # The charge/spin state of each configuration is needed to recognize unchanged
        # trials and to choose the matrices of a "setstate" trial
        self.track_site_state = (
            reject_unchanged is not None or "setstate" in self.trial_types
        )
        self._new_site_state = None  # state found in the last solver run

    def _reference_for_watcher(self, config):
        """Tell abics_spinqa_watch which state the next run is to be compared with"""
        output_dir = os.path.join(os.getcwd(), "output")
        unchanged.clear(output_dir)
        if self.reject_unchanged is None:
            return
        # getattr: calc.pickle can come from a version without site_state
        state = getattr(config, "site_state", None)
        if state is not None:
            unchanged.write_reference(output_dir, state, **self.reject_unchanged)

    def _read_site_state(self):
        self._new_site_state = None
        if not self.track_site_state:
            return
        try:
            self._new_site_state = unchanged.read_site_state(
                os.path.join(os.getcwd(), "output", "OUTCAR")
            )
        except OSError as e:
            logger.warning(f"LPR: could not read the charge/spin state: {e!r}")
            return
        if self._new_site_state is None:
            logger.warning(
                "LPR: no site moments in OUTCAR; if this state is accepted, unchanged "
                "trials cannot be recognized (LORBIT >= 10 is needed)"
            )

    def _record_run_status(self, prep_step):
        """
        Read the summary of the solver run in ./output. Never raises: a problem
        with the log must not stop or change the sampling.
        """
        self.last_run_status = {}
        if not self.read_run_status or prep_step:
            return
        try:
            self.last_run_status = self.abinitio_run.output.get_run_status(
                os.path.join(os.getcwd(), "output")
            )
        except Exception as e:
            logger.warning(f"LPR: could not read the status of the solver run: {e!r}")

    def internal_energy(self, config, prep_step=False, post_step=False):
        """
        Calculate total energy

        Parameters
        ----------
        config: config object
            Configurations

        Returns
        -------
        energy: float
        """
        if config.internal_energy is None:
            config.internal_energy = self._calc_energy(config, prep_step, post_step)
            if self.track_site_state:
                config.site_state = self._new_site_state

        return config.internal_energy

    def energy(self, config, prep_step=False, post_step=False):
        if config.energy is None:
            config.energy = self.internal_energy(config, prep_step, post_step)
        return config.energy

    def _algo_next(self, algo, prep_step=False, post_step=False, constrained=False):
        """ALGO (and the extra tags of a constrained run) of the next input written by the solver"""
        solver_input = getattr(self.abinitio_run, "base_solver_input", None)
        if solver_input is None or (post_step and not prep_step):
            return
        if algo:
            solver_input.algo_once = algo
        if constrained and self.constrained_incar:
            solver_input.incar_once = dict(self.constrained_incar)

    def _calc_energy(self, config, prep_step=False, post_step=False, algo=None):
        config.structure.sort(key=lambda site: site.species_string)
        structure = config.structure
        wavefunc = config.wavefunc
        occ_matrices = None #config.occ_matrices
        structure0 = structure
        wavefunc0 = wavefunc
        occ_matrices0 = occ_matrices
        self._algo_next(algo, prep_step, post_step)
        if prep_step:
            self._reference_for_watcher(config)
        results = self.abinitio_run.submit(
            structure,
            os.path.join(os.getcwd(), "output"),
            prep_step,
            post_step,
            wavefunc,
            return_wave=True,
            return_onsite_matrices=self.use_onsite_matrices,
        )
        if self.use_onsite_matrices:
            energy, structure, wavefunc, occ_matrices = results
        else:
            energy, structure, wavefunc = results
            occ_matrices = None
        self._record_run_status(prep_step)
        self._read_site_state()

        config.structure_norel = structure0
        config.wavefunc0 = wavefunc0
        config.occ_matrices0 = occ_matrices0
        config.structure = structure
        config.wavefunc = wavefunc
        config.occ_matrices = occ_matrices
        return np.float64(energy)

    def _calc_energy_occmatctrl(
        self, config, matrix_atom_index, prep_step=False, post_step=False
    ):
        config.structure.sort(key=lambda site: site.species_string)
        structure = config.structure
        wavefunc = config.wavefunc
        occ_matrices = config.occ_matrices
        structure0 = structure
        wavefunc0 = wavefunc
        occ_matrices0 = occ_matrices
        self._algo_next(self.constrained_algo, prep_step, post_step, constrained=True)
        energy, structure, wavefunc, occ_matrices = self.abinitio_run.submit(
            structure,
            os.path.join(os.getcwd(), "output"),
            prep_step,
            post_step,
            wavefunc,
            return_wave=True,
            occ_matrices=occ_matrices,
            return_onsite_matrices=True,
            invert_spin=True,
            matrix_atom_index=matrix_atom_index,
        )

        config.structure_norel = structure0
        config.wavefunc0 = wavefunc0
        config.occ_matrices0 = occ_matrices0
        config.structure = structure
        config.wavefunc = wavefunc
        config.occ_matrices = occ_matrices
        return np.float64(energy)

    def _calc_constrained(self, config, atom, matrices, prep_step=False, post_step=False):
        """
        Relaxation with the occupation matrices of one atom (index in the structure)
        fixed by occupation matrix control. Its energy is not used; the structure
        and wave function are the start of the run without the constraint.
        """
        from abics.applications.latgas_abinitio_interface.vasp import OnsiteMatrices

        config.structure.sort(key=lambda site: site.species_string)
        output_dir = os.path.join(os.getcwd(), "output")
        if prep_step:
            # the state is changed on purpose here: nothing for the watcher to compare
            unchanged.clear(output_dir)
        occ_matrices = OnsiteMatrices(
            [[np.asarray(m).tolist() for m in matrices]], atom_start=atom + 1
        )
        self._algo_next(self.constrained_algo, prep_step, post_step, constrained=True)
        energy, structure, wavefunc = self.abinitio_run.submit(
            config.structure,
            output_dir,
            prep_step,
            post_step,
            config.wavefunc,
            return_wave=True,
            occ_matrices=occ_matrices,
            invert_spin=False,
            matrix_atom_index=0,
        )
        config.structure = structure
        config.wavefunc = wavefunc

    def _choose_state(self, config):
        """
        Pick an atom and the preset occupation matrices to impose on it

        Returns
        -------
        atom: int
            Index in the structure
        target: (label, majority spin component, [spin 1, spin 2])
        before: (label, majority spin component, difference) or None
            Preset closest to the present state of the atom
        """
        pool = self.occupation_pool
        state = getattr(config, "site_state", None)
        if state is None or not state.get("matrices"):
            raise InputError(
                '"setstate" trials need the onsite density matrices of the present '
                "configuration (LDAUPRINT = 1 or 2 and LORBIT >= 10 in the INCAR)"
            )
        atoms = [
            i
            for i, site in enumerate(config.structure.sites)
            if site.species_string in self.perturb_species
            and site.species_string in pool["states"]
            and str(i + 1) in state["matrices"]
        ]
        # Atoms are tried in random order until one has a preset that differs
        # from its present state
        for k in rand.permutation(len(atoms)):
            atom = atoms[k]
            presets = pool["states"][config.structure.sites[atom].species_string]
            current = state["matrices"][str(atom + 1)]
            candidates = state_candidates(presets, current, pool["same_tol"], pool["spin"])
            if candidates:
                target = candidates[rand.randint(len(candidates))]
                return atom, target, nearest_state(presets, current)
            logger.info(f"LPR: no preset state differs from that of atom {atom + 1}")
        raise InputError(
            '"setstate": no atom has a preset occupation matrix that differs from its '
            "present state"
        )

    def trialstep(self, config, energy_now, prep_step=False, post_step=False):
        """

        Parameters
        ----------
        config: config object
            Configurations
        energy_now: float
            Present energy

        Returns
        -------
        dconfig: float
            Difference of configurations
        dE : float
            Difference of energies
        """

        e0 = energy_now

        # Back up structure and defect_sublattices
        structure0 = copy.deepcopy(config.structure)
        structure_norel0 = copy.deepcopy(config.structure_norel)
        wavefunc0 = copy.deepcopy(config.wavefunc)
        occ_matrices0 = copy.deepcopy(config.occ_matrices)

        numAtoms = len(config.structure)

        
        # Randomly pick one atom of the species allowed to be perturbed
        candidates = [
            i
            for i in range(numAtoms)
            if config.structure.sites[i].species_string in self.perturb_species
        ]
        if not candidates:
            raise InputError(
                f"No site of species {self.perturb_species} found in the structure"
            )
        perturb_site = rand.choice(candidates)

        trial_type = rand.choice(self.trial_types, p=self.trial_probs)
        trial_info = {}
        if trial_type == "perturb":
            # Move it in a random direction
            logger.info("LPR: trial type is perturb")
            r = rand.randn(3)
            norm = np.linalg.norm(r)
            if norm != 0.0:
                config.structure.sites[perturb_site].coords += (
                    r / norm * self.perturb_distance
                )
            #if prep_step:
            #    logger.info("LPR: Preparing input file for perturb trialstep in repl_dir/output; the user is responsible for running the calculation")
            new_internal_energy = self._calc_energy(config, prep_step=prep_step, post_step=post_step)
        elif trial_type == "moveinout":
            # Move neighboring atoms away or closer
            logger.info("LPR: trial type is moveinout")
            NNinfo = self.NNanalyzer.get_nn_info(config.structure, perturb_site)
            num_neighbors = len(NNinfo)
            move = rand.choice([-1, 1]) * self.moveinout_distance
            for NNdata in NNinfo:
                dcoord = (
                    NNdata["site"].frac_coords
                    + NNdata["image"]
                    - config.structure[perturb_site].frac_coords
                )
                dcoord = np.dot(dcoord, config.structure.lattice.matrix)
                dcoord = dcoord / np.linalg.norm(dcoord) * move
                config.structure[NNdata["site_index"]].coords += dcoord
            #if prep_step:
            #    logger.info("LPR: Preparing input file for moveinout trialstep in repl_dir/output; the user is responsible for running the calculation")
            new_internal_energy = self._calc_energy(config, prep_step=prep_step, post_step=post_step)

        elif trial_type == "setstate":
            # Impose preset occupation matrices on one atom, relax, then release the
            # constraint and relax again
            perturb_site, target, before = self._choose_state(config)
            label, majority, matrices = target
            logger.info(
                f"LPR: trial type is setstate: atom {perturb_site + 1}, state {label!r}, "
                f"majority spin component {majority}"
            )
            trial_info = {
                "target_state": label,
                "target_spin": int(majority),
                "state_before": "" if before is None else before[0],
            }
            occmatrix = os.path.join(os.getcwd(), "output", "OCCMATRIX")
            if prep_step or post_step:
                # prep/post mode; the file OCCMATRIX tells which run was the last one
                if prep_step or os.path.exists(occmatrix):
                    self._calc_constrained(config, perturb_site, matrices, prep_step, post_step)
                    # only reached after the constrained run: prepare the free one
                    os.remove(occmatrix)
                    logger.info("LPR: turn off OCCMATRIX control")
                    new_internal_energy = self._calc_energy(config, prep_step=True, post_step=False, algo=self.release_algo)
                else:
                    new_internal_energy = self._calc_energy(config, prep_step=False, post_step=True)
            else:
                self._calc_constrained(config, perturb_site, matrices)
                new_internal_energy = self._calc_energy(config, algo=self.release_algo)
            new = self._new_site_state
            if new is not None and str(perturb_site + 1) in new.get("matrices", {}):
                final = new["matrices"][str(perturb_site + 1)]
                presets = self.occupation_pool["states"][
                    structure0.sites[perturb_site].species_string
                ]
                after = nearest_state(presets, final)
                if after is not None:
                    trial_info["state_after"] = after[0]
                if np.shape(final) == np.shape(matrices):
                    trial_info["target_reached"] = bool(
                        np.abs(np.asarray(final) - matrices).max()
                        <= self.occupation_pool["same_tol"]
                    )

        else:
            # Pick a site from occ_matrices and flip its spin
            if config.occ_matrices is None:
                raise InputError("occ_matrices is not set in config")
            matrix_atom_index = rand.choice(range(config.occ_matrices.num_atoms))
            # atom to report in the log
            perturb_site = config.occ_matrices.atom_start - 1 + matrix_atom_index
            logger.info("LPR: OCCMATRIX control run with atom id: %s", matrix_atom_index)
            # Initial run with OCCMATRIX control
            occ_mat_ctrl_run = self._calc_energy_occmatctrl(config, matrix_atom_index, prep_step, post_step)

            if prep_step == False and post_step == True:
                # prep/post mode; use OCCMATRIX existence to check progress
                if os.path.exists(os.path.join(os.getcwd(), "output", "OCCMATRIX")):
                    # Initial run has been completed; it's time to prep the calc. with OCCMATRIX control turned off
                    os.remove(os.path.join(os.getcwd(), "output", "OCCMATRIX"))
                    logger.info("LPR: turn off OCCMATRIX control")
                    new_internal_energy = self._calc_energy(config, prep_step=True, post_step=False, algo=self.release_algo)
                    #logger.info("done prep in trialstep")
                else:
                    # The run without OCCMATRIX control has completed; postprocess it
                    new_internal_energy = self._calc_energy(config, prep_step=False, post_step=True)
                    logger.info("LPR: done postprocess for OCCMATRIX control run")
            else:
                # don't worry about prep/post mode
                new_internal_energy = self._calc_energy(config, prep_step=False, post_step=False, algo=self.release_algo)
        new_energy = new_internal_energy
        self.last_trial = {
            "trial_type": str(trial_type),
            "atom": int(perturb_site) + 1,
            "species": structure0.sites[perturb_site].species_string,
            "energy_before": float(e0),
            "energy_trial": float(new_energy),
            "accepted": False,  # set to True by newconfig()
            "early_rejected": False,
        }
        self.last_trial.update(trial_info)
        # return old structure
        structure = config.structure
        structure_norel = config.structure_norel
        wavefunc = config.wavefunc
        config.structure = structure0
        config.structure_norel = structure_norel0
        config.wavefunc = wavefunc0

        # Simply pass new structure and latgas_rep  in dconfig to be used by newconfig():
        dconfig = structure, structure_norel, wavefunc, new_energy, new_internal_energy
        if e0 == float("inf"):
            dE = new_energy
        else:
            dE = new_energy - e0

        if post_step:
            found = unchanged.read_unchanged(os.path.join(os.getcwd(), "output"))
            if found is not None:
                # Not relaxed, so its energy means nothing: never accept it. The random
                # number of the Metropolis test is still drawn.
                logger.info(f"LPR: charge/spin state unchanged, trial rejected: {found}")
                self.last_trial["early_rejected"] = True
                # for the log: the last energy is that of an interrupted SCF cycle
                self.last_trial["energy_trial"] = unchanged.energy_of_step(
                    os.path.join(os.getcwd(), "output", "OSZICAR"), found.get("ionic_step")
                )
                dE = float("inf")

        return dconfig, dE

    def newconfig(self, config, dconfig):
        """
        Update config by the trial step, dconfig

        Parameters
        ----------
        config: config object
            Configuration
        dconfig: config object
            Difference of configuration

        Returns
        -------
        config: config object
            New configuration
        """
        (
            config.structure,
            config.structure_norel,
            config.wavefunc,
            config.energy,
            config.internal_energy,
        ) = dconfig
        if self.track_site_state:
            config.site_state = self._new_site_state
        if self.last_trial is not None:
            self.last_trial["accepted"] = True
        return config


def base_structure(lat, dict_str):
    """

    Parameters
    ----------
    lat: pymatgen.Lattice
    dict_str: dict
        Dictionary of base structure

    Returns
    -------
    st: pymatgen.Structure
    """
    if len(dict_str) == 1 and not dict_str[0]:
        return Structure(
            lattice=lat,
            species=[],
            coords=[],
            site_properties={
                "seldyn": np.zeros((0, 3), dtype=bool),
                "magnetization": np.zeros(0),
            },
        )
    elems = []
    coords = []
    relaxations = []
    magnetizations = []
    for tc in dict_str:
        if "type" not in tc:
            raise InputError('"type" is not found in "base_structure"')
        sp = tc["type"]
        crds = read_matrix(tc["coords"])
        n = crds.shape[0]

        if "relaxation" in tc:
            relax = read_matrix(tc["relaxation"], dtype=bool)
            m = relax.shape[0]
            if m != n:
                raise InputError(
                    'number of base atoms mismatch: "coords"={}, "relaxation"={}'.format(
                        n, m
                    )
                )
        else:
            relax = np.ones((n, 3), dtype=bool)  # all True

        if "magnetization" in tc:
            mag = tc["magnetization"]
            if not isinstance(mag, list):
                raise InputError('"magnetization" should be a list of floats')
            try:
                mag = [float(x) for x in mag]
            except ValueError:
                raise InputError('"magnetization" should be a list of floats')
            m = len(mag)
            if m != n:
                raise InputError(
                    'number of base atoms mismatch: "coords"={}, "magnetization"={}'.format(
                        n, m
                    )
                )
        else:
            mag = np.zeros(n)

        elems.append([sp] * n)
        coords.append(crds)
        relaxations.append(relax)
        magnetizations.append(mag)
    elems = sum(elems, [])
    coords = np.concatenate(coords, axis=0)
    relaxations = np.concatenate(relaxations, axis=0)
    magnetizations = np.concatenate(magnetizations, axis=0)

    return Structure(
        lattice=lat,
        species=elems,
        coords=coords,
        site_properties={"seldyn": relaxations, "magnetization": magnetizations},
    )


class config:
    """This class defines the config with spin wave"""

    def __init__(self, base_structure, wavefunc=None, occ_matrices=None):
        """

        Parameters
        ----------
        base_structure : pymatgen.Structure
            Structure of base sites (unsampled sites)
        wavefunc : wavefunc object
            object containing wave function info
        """
        self.base_structure = base_structure
        self.structure = base_structure
        self.wavefunc = wavefunc
        self.occ_matrices = occ_matrices
        self.internal_energy = None
        self.energy = None


class ObserverParams:
    def __init__(self):
        pass

    @classmethod
    def from_dict(cls, d):
        """

        Parameters
        ----------
        d: dict
            Dictionary

        Returns
        -------
        oparams: ObserverParams
            self
        """
        if "observer" in d:
            d = d["observer"]
        params = cls()
        # params.ignored_species = d["ignored_species"]
        return params

    @classmethod
    def from_toml(cls, f):
        """

        Parameters
        ----------
        f: str
            Name of input toml File

        Returns
        -------
        oparams : ObserverParams
            self
        """
        import toml

        return cls.from_dict(toml.load(f))
