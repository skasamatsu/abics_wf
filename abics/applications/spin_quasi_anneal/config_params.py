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

import logging
import os

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.vasp.inputs import Incar

from .model_setup import config, base_structure

from abics.applications.latgas_abinitio_interface.vasp import Wavefunc
from abics.exception import InputError
from abics.util import read_matrix

logger = logging.getLogger("main")

# Å; atoms further than this from their site in [config] suggest a different atom order
MAX_INIT_DISPLACEMENT = 1.0


class DFTConfigParams:
    def __init__(self, dconfig):
        """
        Get information from dictionary

        Parameters
        ----------
        dconfig: dict
            Dictionary
        """

        if "config" in dconfig:
            dconfig = dconfig["config"]

        if "unitcell" not in dconfig:
            raise InputError('"unitcell" is not found in the "config" section.')
        self.lat = Lattice(read_matrix(dconfig["unitcell"]))

        self.supercell = dconfig.get("supercell", [1, 1, 1])


        if "base_structure" not in dconfig:
            raise InputError('"base_structure" is not found in the "config" section.')
        self.base_structure = base_structure(self.lat, dconfig["base_structure"])
        self.base_structure.make_supercell(self.supercell)
        

    @classmethod
    def from_dict(cls, d):
        return cls(d)

    @classmethod
    def from_toml(cls, f):
        """

        Get information from toml file.

        Parameters
        ----------
        f: str
            Name of input toml File

        Returns
        -------
        cls.from_dict: DFTConfigParams object
            Parameters for DFT solver
        """
        import toml

        return cls(toml.load(f))


def spinQA_config(cparam: DFTConfigParams):
    """
    Get configuration information

    Parameters
    ----------
    cparam: DFTConfigParams object
        Parameters for DFT solver

    Returns
    -------
    spinel_config: config object
        spinel configure object
    """
    spinQA_config = config(
        cparam.base_structure,
    )
    return spinQA_config


def set_initial_state(config, init_dir, base_input_dir, read_wavefunc=True):
    """
    Start from a finished VASP run instead of the structure in the "config" section:
    take the atomic positions from CONTCAR and the wave function from WAVECAR.
    Step 0 is still calculated, but it then starts from this state.

    Parameters
    ----------
    config: config object
        Configuration to be changed
    init_dir: str
        Directory of the finished run
    base_input_dir: str
        Directory with the INCAR of the LPR run
    read_wavefunc: bool
        Set to False if the wave function is not going to be used
    """
    files = {f: os.path.join(init_dir, f) for f in ("CONTCAR", "WAVECAR")}
    for fname in files.values():
        if not os.path.isfile(fname) or os.path.getsize(fname) == 0:
            raise InputError(f"init_dir: {fname} is missing or empty")

    structure = config.structure.copy()
    structure.sort(key=lambda site: site.species_string)
    init = Structure.from_file(files["CONTCAR"])
    init.sort(key=lambda site: site.species_string)
    if [s.species_string for s in init] != [s.species_string for s in structure]:
        raise InputError(
            f"init_dir: composition {init.composition} of {files['CONTCAR']} differs "
            f'from {structure.composition} in the "config" section'
        )
    if not np.allclose(init.lattice.matrix, structure.lattice.matrix, atol=1e-3):
        raise InputError(
            f"init_dir: the cell of {files['CONTCAR']} differs from that in the "
            '"config" section'
        )
    displacement = max(
        a.distance(b) for a, b in zip(structure.sites, init.sites)
    )
    if displacement > MAX_INIT_DISPLACEMENT:
        logger.warning(
            f"LPR: an atom in {files['CONTCAR']} is {displacement:.2f} angstrom away "
            'from its site in the "config" section. Check that the atoms are in the '
            "same order; per-atom tags such as MAGMOM depend on it."
        )

    incar = Incar.from_file(os.path.join(base_input_dir, "INCAR"))
    if incar.get("ISTART", 1) == 0:
        raise InputError("init_dir: ISTART = 0 in the INCAR would ignore the WAVECAR")
    init_incar = os.path.join(init_dir, "INCAR")
    if os.path.isfile(init_incar):
        if Incar.from_file(init_incar).get("MAGMOM") != incar.get("MAGMOM"):
            logger.warning(
                f"LPR: MAGMOM in {init_incar} differs from MAGMOM in the base input"
            )

    # keep the sites of the "config" section and their properties, move the atoms
    for site, new in zip(structure.sites, init.sites):
        site.frac_coords = new.frac_coords
    config.base_structure = structure
    config.structure = structure
    if read_wavefunc:
        config.wavefunc = Wavefunc.from_file(files["WAVECAR"])
    logger.info(f"LPR: the initial state is taken from {init_dir}")
