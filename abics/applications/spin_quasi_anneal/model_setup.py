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
    seldyn = np.array(st.site_properties.get("seldyn", np.ones((N, 3))), dtype=np.float)
    assert seldyn.shape == (N, 3)
    seldyn *= rand.randn(N, 3)
    for i in range(N):
        r = seldyn[i, :]
        norm = np.linalg.norm(r)
        if norm != 0.0:
            st.sites[i].coords += seldyn[i, :] / norm * distance


class dft_spinQA(Model):
    """
    This class defines the DFT spin quasi-annealing  model
    """

    model_name = "dft_latgas"

    def __init__(
        self,
        abinitio_run,
        perturb_distance=0.5,
        moveinout_distance=0.3,
        perturb_species=["Ni", "Mn", "Co", "Fe", "Ti"]
    ):
        """

        Parameters
        ----------
        abinitio_run: runner object
            Runner (manager) of external solver program
        save_history: boolean
        l_update_basestruct: boolean
        check_ion_move: boolean
        ion_move_tol: float
        """
        self.matcher = StructureMatcher(primitive_cell=False, allow_subset=False)
        self.abinitio_run = abinitio_run
        self.perturb_distance = perturb_distance
        self.perturb_species = perturb_species
        self.moveinout_distance = moveinout_distance
        self.NNanalyzer = CutOffDictNN.from_preset("vesta_2019")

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

        return config.internal_energy
    
    def energy(self, config, prep_step=False, post_step=False):
        if config.energy is None:
            config.energy = self.internal_energy(config, prep_step, post_step)
        return config.energy
    
    def _calc_energy(self, config, prep_step=False, post_step=False):
        config.structure.sort(key=lambda site: site.species_string)
        structure = config.structure
        wavefunc = config.wavefunc
        structure0 = structure
        wavefunc0 = wavefunc
        energy, structure, wavefunc = self.abinitio_run.submit(
            structure, os.path.join(os.getcwd(), "output"), prep_step, post_step, wavefunc, 
            return_wave=True)

        config.structure_norel = structure0
        config.wavefunc0 = wavefunc0
        config.structure = structure
        config.wavefunc = wavefunc
        return np.float64(energy)
            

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

        
        numAtoms = len(config.structure)
        

        # Randomly pick one atom
        while True:
            perturb_site = rand.choice(range(numAtoms))
            if config.structure.sites[perturb_site].species_string in self.perturb_species:
                break

        if rand.choice([True,False]):
            # Move it in a random direction
            r = rand.randn(3)
            norm = np.linalg.norm(r)
            if norm != 0.0:
                config.structure.sites[perturb_site].coords += r / norm * self.perturb_distance
        else:
            # Move neighboring atoms away or closer
            NNinfo = self.NNanalyzer.get_nn_info(config.structure, perturb_site)
            num_neighbors = len(NNinfo)
            move = rand.choice([-1,1]) * self.moveinout_distance
            for NNdata in NNinfo:
                dcoord = NNdata['site'].frac_coords + NNdata['image'] - \
                    config.structure[perturb_site].frac_coords
                dcoord = np.dot(dcoord, config.structure.lattice.matrix)
                dcoord = dcoord / np.linalg.norm(dcoord) * move
                config.structure[NNdata['site_index']].coords += dcoord

        #config.structure.perturb(0.2)#self.perturb_distance)
        # do vasp calculation on structure
        print("calc_energy from trialstep")
        new_internal_energy = self._calc_energy(config, prep_step, post_step)
        print("done calc in trialstep")
        new_energy = new_internal_energy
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
        config.structure, config.structure_norel, config.wavefunc, config.energy, config.internal_energy = dconfig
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

    def __init__(
        self,
        base_structure,
        wavefunc=None,
    ):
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
