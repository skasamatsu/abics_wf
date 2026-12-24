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

"""
To deal with VASP
"""

from __future__ import annotations

import os, os.path
import re
import time
from collections import namedtuple

import numpy as np
from pymatgen.io.vasp.inputs import Poscar, VaspInput
from pymatgen.io.vasp.outputs import Oszicar, Outcar
from pymatgen.core import Structure

from .params import ALParams, DFTParams
from .base_solver import SolverBase
import sys

import logging
logger = logging.getLogger("main")

class Wavefunc:
    """
    wavefunc object 
    """
    def __init__(self, wave_str):
        self.wave_str = wave_str

    @staticmethod
    def from_file(fname: str):
        with open(fname, "rb") as fi:
            wave_str = fi.read()
        return Wavefunc(wave_str)
    
    def __str__(self):
        return self.wave_str

    def to_file(self, fname: str):
        with open(fname, "wb") as fi:
            fi.write(self.wave_str)

# SCF steps whose electron count is off by more than this are reported as bad
ELECTRON_TOL = 5.0e-4


def read_run_status(workdir, electron_tol=ELECTRON_TOL):
    """
    Summarize how a VASP run went. Only reads OSZICAR and OUTCAR.

    Parameters
    ----------
    workdir : str
        Path to the working directory.
    electron_tol : float
        Largest accepted |number of electrons - NELECT| of an SCF step

    Returns
    -------
    status : dict
        run_status: "ionic_converged", "ended" (finished without reaching the
            ionic convergence criterion) or "incomplete" (no normal end:
            crashed or killed)
        ionic_steps, scf_steps: numbers of steps
        nelm_hits: finished ionic steps whose SCF cycle used all NELM steps
        max_electron_error: largest |number of electrons - NELECT| (None: not found)
        bad_scf_steps: number of SCF steps above electron_tol
        last_scf_bad: whether the last SCF step of an ionic step was one of them,
            so that its energy and forces are suspect
    """
    ended = converged = last_scf_bad = bad = False
    nelect = nelm = max_error = None
    bad_steps = 0
    with open(os.path.join(workdir, "OUTCAR"), "rb") as fi:
        for line in fi:
            if b"number of electron" in line and line.startswith(b" number of electron"):
                if nelect is None:
                    continue
                try:
                    error = abs(float(line.split()[3]) - nelect)
                except (IndexError, ValueError):  # e.g. "****"
                    error = float("inf")
                if not error < float("inf"):  # also NaN
                    error = float("inf")
                max_error = error if max_error is None else max(max_error, error)
                if error > electron_tol and not bad:
                    bad_steps += 1
                bad = bad or error > electron_tol
            elif b"Iteration" in line:  # a new SCF step
                bad = False
            elif b"total drift" in line:  # forces of an ionic step
                last_scf_bad = last_scf_bad or bad
            elif nelect is None and b"NELECT =" in line:
                nelect = float(line.split()[2])
            elif nelm is None and line.startswith(b"   NELM   ="):
                nelm = int(line.split(b"=")[1].split(b";")[0])
            elif b"reached required accuracy" in line:
                converged = True
            elif b"General timing" in line:
                ended = True

    ionic_steps = scf_steps = nelm_hits = n = 0
    with open(os.path.join(workdir, "OSZICAR"), "r", errors="replace") as fi:
        for line in fi:
            if re.match(r"[A-Z]+: ", line):
                n += 1
                scf_steps += 1
            elif "F=" in line:
                ionic_steps += 1
                if nelm is not None and n >= nelm:
                    nelm_hits += 1
                n = 0

    if not ended:
        run_status = "incomplete"
    elif converged:
        run_status = "ionic_converged"
    else:
        run_status = "ended"
    return {
        "run_status": run_status,
        "ionic_steps": ionic_steps,
        "scf_steps": scf_steps,
        "nelm_hits": nelm_hits,
        "max_electron_error": max_error,
        "bad_scf_steps": bad_steps,
        "last_scf_bad": last_scf_bad,
    }


class OnsiteMatrices:
    """
    Onsite density matrix object
    """
    def __init__(self, matrices, atom_start=1):
        self.matrices = matrices
        self.num_atoms = len(matrices)
        self.atom_start = atom_start

    @staticmethod
    def from_outcar(outcar_path):
        """
        Read onsite density matrices from OUTCAR file using pymatgen.
        Only returns matrices from the last SCF iteration.
        
        Parameters
        ----------
        outcar_path : str
            Path to OUTCAR file
        
        Returns
        -------
        tuple
            (outcar_object, matrices_filtered, num_atoms)
        """
        try:
            outcar = Outcar(outcar_path)
            
            if not outcar.has_onsite_density_matrices:
                print("Error: OUTCAR does not contain onsite density matrices")
                sys.exit(1)
            
            # Get matrices from outcar.data
            matrices = outcar.data.get('onsite_density_matrices')
            if matrices is None:
                print("Error: Could not extract onsite density matrices from outcar.data")
                sys.exit(1)
            
            # Find first/last atom numbers from "atom = XXX" lines.
            first_atom, last_atom = OnsiteMatrices.find_first_and_last_atom_count(
                outcar_path
            )

            if first_atom is None or last_atom is None:
                print("Error: Could not determine number of atoms from OUTCAR")
                sys.exit(1)

            num_atoms = last_atom - first_atom + 1
            if num_atoms <= 0:
                print(
                    f"Error: Invalid atom range from OUTCAR (first={first_atom}, last={last_atom})"
                )
                sys.exit(1)
            
            # Filter to only last num_atoms entries (last iteration)
            if num_atoms <= len(matrices):
                matrices_filtered = matrices[-num_atoms:]
            else:
                print(f"Error: num_atoms ({num_atoms}) exceeds total matrices ({len(matrices)})")
                sys.exit(1)
            return OnsiteMatrices(matrices_filtered, atom_start=first_atom)

        except Exception as e:
            print(f"Error reading OUTCAR: {e}")
            sys.exit(1)
        

        
    def to_occmatrix(self, atom_index=0, output_file=None, invert_spin=False):
        """
        Extract and print onsite matrix in OCCMATRIX format.
        
        Parameters
        ----------
        outcar : Outcar
            Parsed OUTCAR object
        matrices : list
            List of onsite density matrices from outcar.data
            matrices[atom_idx] contains matrices for that atom's spin up and spin down
        atom_index : int
            Atom index (0-based)
        output_file : str, optional
            Output file path (default: stdout)
        invert_spin : bool
            If True, invert spin component order in output
        """
        
        if self.matrices is None:
            print("No matrices data available")
            return
        
        # Use atom_index directly (0-based)
        if atom_index >= len(self.matrices):
            print(f"Atom index {atom_index} not found in matrices")
            print(f"Available indices (0-based): 0 to {len(self.matrices) - 1}")
            return
        
        atom_matrices = self.matrices[atom_index]

        # Normalize to a simple list of spin matrices in the original order.
        if isinstance(atom_matrices, dict):
            spin_matrices = [matrix for _, matrix in atom_matrices.items()]
        elif isinstance(atom_matrices, (list, tuple)):
            spin_matrices = list(atom_matrices)
        else:
            spin_matrices = [atom_matrices]

        if len(spin_matrices) == 0:
            print(f"No onsite matrices found for atom {atom_index}")
            return

        if invert_spin:
            spin_matrices = list(reversed(spin_matrices))

        first_matrix = spin_matrices[0]
        nrows = len(first_matrix)
        l_quantum = (nrows - 1) // 2
        nspin = len(spin_matrices)

        # OCCMATRIX header format:
        # line 1: number of atoms specified in this file (single atom output -> 1)
        # line 2: atom id, L quantum number, and nspin (2 for spin-polarized, 1 otherwise)
        output_lines = []
        output_lines.append("1")
        output_lines.append(f"{self.atom_start + atom_index} {l_quantum} {nspin}")

        for i, matrix in enumerate(spin_matrices):
            output_lines.append(f"spin component  {i + 1}")
            for row in matrix:
                output_lines.append("  " + "  ".join(f"{val:8.4f}" for val in row))
        
        output_text = "\n".join(output_lines) + "\n\n"
        
        if output_file:
            with open(output_file, 'w') as f:
                f.write(output_text)
            logger.info(f"OCCMATRIX written to {output_file}")
        else:
            print(output_text)
        
    @staticmethod    
    def find_first_and_last_atom_count(outcar_path):
        """
        Find atom numbers with onsite density matrix data by searching
        for "atom = XXX" lines in the OUTCAR file.
        
        Parameters
        ----------
        outcar_path : str
            Path to OUTCAR file
        
        Returns
        -------
        tuple[int | None, int | None]
            (first_atom, last_atom) from "atom = XXX" lines (1-based).
        """
        first_atom = None
        last_atom = None
        try:
            with open(outcar_path, 'r') as f:
                for line in f:
                    match = re.match(r'\s*atom\s*=\s*(\d+)', line)
                    if match:
                        atom_idx = int(match.group(1))
                        if first_atom is None:
                            first_atom = atom_idx
                        last_atom = atom_idx
        except Exception as e:
            print(f"Warning: Could not determine last atom count: {e}")

        return first_atom, last_atom

    @staticmethod
    def find_last_atom_count(outcar_path):
        """
        Backward-compatible helper returning only the last atom number.
        """
        _, last_atom = OnsiteMatrices.find_first_and_last_atom_count(outcar_path)
        return last_atom        


class VASPSolver(SolverBase):
    """
    VASP solver

    Attributes
    ----------
    path_to_solver : str
        Path to the solver
    input : VASPSolver.Input
        Input manager
    output : VASPSolver.Output
        Output manager
    """

    def __init__(self, path_to_solver, ignore_species=None):
        """
        Initialize the solver.

        Parameters
        ----------
        path_to_solver : str
            Path to the solver.
        """
        super(VASPSolver, self).__init__(path_to_solver)
        self.path_to_solver = path_to_solver
        self.input = VASPSolver.Input(ignore_species)
        self.output = VASPSolver.Output()

    def name(self):
        return "VASP"

    class Input(object):
        """
        Input manager for VASP

        Attributes
        ----------
        base_info : dict
            Common parameters
        pos_info : pymatgen.Structure
            Atom positions
        """

        def __init__(self, ignore_species):
            self.base_info = None
            self.pos_info = None
            self.ignore_species = ignore_species
            self.wavefunc = None
            self.occ_matrix = None

        def from_directory(self, base_input_dir):
            """

            Parameters
            ----------
            base_input_dir : str
                Path to the directory including base input files.
            Returns
            -------
            base_vasp_input : VaspInput (defined in pymatgen)
                vasp input object
            """
            self.base_vasp_input = VaspInput.from_directory(base_input_dir)
            self.base_info = self.base_vasp_input.get("INCAR")
            return self.base_vasp_input

        def update_info_by_structure(self, structure, wavefunc=None, occ_matrices=None, matrix_atom_index=0, invert_spin=False):
            """
            Update information by structure file

            Parameters
            ----------
            structure : pymatgen.Structure
                Atomic structure
            wavefunc : Wavefunc, optional
                Wave function object
            occ_matrices : OnsiteMatrices, optional
                Onsite density matrices
            matrix_atom_index : int, optional
                Atom index for onsite matrix (default: 0)
            invert_spin : bool, optional
                Whether to invert spin component order (default: False)
            """
            if self.ignore_species is not None:
                structure = structure.copy()
                structure.remove_species(self.ignore_species)
                structure.sort(key=lambda site: site.species_string)
            if "seldyn" in structure.site_properties.keys():
                self.pos_info = Poscar(
                    structure=structure,
                    selective_dynamics=structure.site_properties["seldyn"],
                )
            else:
                self.pos_info = Poscar(structure=structure)
            self.base_vasp_input.update({"POSCAR": self.pos_info})
            self.wavefunc = wavefunc
            self.occ_matrices = occ_matrices
            self.matrix_atom_index = matrix_atom_index
            self.invert_spin = invert_spin
            #print("self.occ_matrices:", self.occ_matrices)

        def update_info_from_files(self, workdir, rerun):
            """
            Update information from output files.

            Parameters
            ----------
            workdir: str
                Path to working directory.
            rerun: int
                Mode for rerunning (0: not rerun, 1: rerun (base file is replaced by new one))
            """
            if rerun == 1:
                info_dict = ["BASE", "POS"]
            elif rerun > 0:
                info_dict = ["POS"]

            # Add update procedure
            # 1. Check kind of the update information
            # 2. Replace the information
            for info in info_dict:
                if info == "BASE":
                    # Modify parameters
                    self.base_info = self.base_vasp_input.get("INCAR")
                    if self.base_info is None:
                        raise AttributeError("Fail to set base_info.")
                    self.base_info.update({"IBRION": 3, "POTIM": 0.2})
                    self.base_vasp_input.update({"INCAR": self.base_info})
                elif info == "POS":
                    # Update positions
                    self.pos_info = Poscar.from_file(os.path.join(workdir, "CONTCAR"))
                    self.base_vasp_input.update({"POSCAR": self.pos_info})

        def enable_onsite_matrix_output(self):
            """
            Make VASP print the onsite density matrices to OUTCAR
            (LDAUPRINT >= 2), which is required by OnsiteMatrices.from_outcar.
            """
            if self.base_info is None:
                raise AttributeError("Fail to set base_info.")
            if int(self.base_info.get("LDAUPRINT", 0)) < 2:
                self.base_info.update({"LDAUPRINT": 2})

        def write_input(self, output_dir):
            """
            Generate input files of the solver program.

            Parameters
            ----------
            output_dir : str
                Path to output directory.
            """
            if self.base_info is None:
                raise AttributeError("Fail to set base_info.")
            # ALGO for this input only, set by the caller (attribute algo_once); the
            # value of the base INCAR is put back after writing
            algo_once = getattr(self, "algo_once", None)
            self.algo_once = None
            algo_base = self.base_info.get("ALGO")
            # other INCAR tags for this input only (attribute incar_once, a dict)
            incar_once = getattr(self, "incar_once", None) or {}
            self.incar_once = None
            incar_base = {k: self.base_info.get(k) for k in incar_once}
            if self.occ_matrices is not None:
                # Write onsite matrix to OCCMATRIX
                OCCMATRIX_path = os.path.join(output_dir, "OCCMATRIX")
                #print(self.occ_matrices)
                self.occ_matrices.to_occmatrix(atom_index=self.matrix_atom_index, output_file=OCCMATRIX_path, invert_spin=self.invert_spin)
                # Update INCAR to include OCCMATRIX flag if needed
                self.base_info.update({"OCCEXT": 1})
                #print("OCCEXT1")
                # We've found that ALGO=Damped works best for occupation matrix control
                if algo_once is None:
                    self.base_info.update({"ALGO": "Damp"})
            elif "OCCEXT" in self.base_info:
                # reset a flag left by an earlier step; leave plain inputs untouched
                self.base_info.update({"OCCEXT": 0})
                #print("OCCEXT0")

            if self.wavefunc is not None and self.base_info.get("ISTART") not in (1, 2, 3):
                # otherwise VASP may ignore the WAVECAR written below
                if "ISTART" in self.base_info:
                    logger.warning(
                        "ISTART = {} in the INCAR is changed to 1 to read the WAVECAR".format(
                            self.base_info["ISTART"]
                        )
                    )
                self.base_info.update({"ISTART": 1})

            if algo_once is not None:
                self.base_info.update({"ALGO": algo_once})
            self.base_info.update(incar_once)
            self.base_vasp_input.write_input(output_dir=output_dir)
            for k, v in incar_base.items():
                if v is None:
                    self.base_info.pop(k, None)
                else:
                    self.base_info.update({k: v})
            if algo_once is not None:
                if algo_base is None:
                    self.base_info.pop("ALGO", None)
                else:
                    self.base_info.update({"ALGO": algo_base})

            if self.wavefunc is not None:
                with open(os.path.join(output_dir, "WAVECAR"), 'wb') as fi:
                    fi.write(self.wavefunc.__str__())

        def cl_args(self, nprocs, nthreads, workdir):
            """
            Generate command line argument of the solver program.

            Parameters
            ----------
            nprocs : int
                The number of processes.
            nthreads : int
                The number of threads.
            workdir : str
                Path to the working directory.

            Returns
            -------
            args : list[str]
                Arguments of command
            """
            return [workdir]

    class Output(object):
        """
        Output manager.
        """

        # def __init__(self):
        #    self.drone = SimpleVaspToComputedEntryDrone(inc_structure=True)
        #    self.queen = BorgQueen(self.drone)

        def get_results(self, workdir, return_wave=False, return_onsite_matrices=False):
            """
            Get energy and structure obtained by the solver program.

            Parameters
            ----------
            workdir : str
                Path to the working directory.

            Returns
            -------
            phys : named_tuple("energy", "structure")
                Total energy and atomic structure.
                The energy is measured in the units of eV
                and coodinates is measured in the units of Angstrom.
            """
            # Read results from files in output_dir and calculate values

            fields = ["energy", "structure"]
            if return_wave:
                fields.append("wavefunc")
            if return_onsite_matrices:
                fields.append("onsite_matrices")
            Phys = namedtuple("PhysValues", fields)

            # Make sure output is newer than input
            counter = 0
            while True:
                st_in = os.stat(os.path.join(workdir, "INCAR"))
                st_out = os.stat(os.path.join(workdir, "OSZICAR"))
                if st_in.st_mtime - st_out.st_mtime < 0:
                    break
                elif counter > 10:
                    raise TimeoutError(
                        "VASP OSZICAR is older than INCAR and no update was seen for 1 minute. "
                        "If VASP was actually run, then this might be due to a very slow file system."
                    )
                else:
                    print(
                        "VASP OSZICAR is older than INCAR; waiting for file system update"
                    )
                    counter += 1
                    time.sleep(10)

            energy = Oszicar(os.path.join(workdir, "OSZICAR")).final_energy
            structure = Structure.from_file(os.path.join(workdir, "CONTCAR"))

            results = [np.float64(energy), structure]
            if return_wave:
                results.append(Wavefunc.from_file(os.path.join(workdir, "WAVECAR")))
            if return_onsite_matrices:
                results.append(OnsiteMatrices.from_outcar(os.path.join(workdir, "OUTCAR")))
            return Phys(*results)

        def get_run_status(self, workdir):
            """
            Summarize how the VASP run in workdir went (see read_run_status)
            """
            return read_run_status(workdir)

    def solver_run_schemes(self):
        return ("mpi_spawn_ready",)

    # -- factory

    @classmethod
    def create(cls, params: ALParams | DFTParams):
        path = params.path
        ignore_species = params.ignore_species
        return cls(path, ignore_species)
