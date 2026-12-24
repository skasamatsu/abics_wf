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
Early rejection of LPR trials that stay in the same charge/spin state.

abICS writes the site moments and onsite density matrices of the current (last
accepted) state to output/REFERENCE_STATE.json together with the input of a trial.
abics_spinqa_watch runs VASP, compares the state after every ionic step whose SCF cycle
converged with this file and, if nothing has changed, writes output/UNCHANGED.json and stops VASP with a
STOPCAR. abICS then rejects the trial.

This module is also the wrapper around VASP, which runs next to VASP on a compute node:
standard library only (no MPI; NumPy would start a thread per core).
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys

REFERENCE = "REFERENCE_STATE.json"
UNCHANGED = "UNCHANGED.json"

_number = re.compile(r"[-+]?\d+\.\d+")


class SiteStateParser:
    """
    Read the site moments and onsite density matrices from an OUTCAR, line by line.

    states is the number of ionic steps read so far, state that of the last one:
    {"moments": [m, ...], "matrices": {"atom": [spin 1, spin 2]}}
    converged tells whether the SCF cycle of that step reached EDIFF.
    """

    def __init__(self):
        self.states = 0
        self.state = None
        self.converged = False
        self._matrices = {}
        self._atom = None  # atom whose matrices are being read
        self._dim = 0
        self._rows = None
        self._moments = None
        self._scf = False  # an SCF step has been seen since the last state
        self._ediff = False  # EDIFF has been reached in the last SCF step

    def feed(self, line):
        if self._moments is not None:  # inside "magnetization (x)"
            words = line.split()
            if words and words[0].isdigit():
                try:
                    self._moments.append(float(words[-1]))
                except ValueError:
                    self._moments.append(float("nan"))
            elif words and words[0] == "tot":
                if self._scf:  # VASP prints the last moments again when it ends
                    self.state = {"moments": self._moments, "matrices": self._matrices}
                    self.converged = self._ediff
                    self.states += 1
                    self._matrices, self._scf = {}, False
                self._moments = None
        elif self._rows is not None:
            row = [float(x) for x in _number.findall(line)]
            if len(row) == self._dim:
                self._rows.append(row)
                if len(self._rows) == self._dim:
                    self._matrices[self._atom].append(self._rows)
                    self._rows = None
            elif line.strip():  # not a matrix after all
                self._rows = None
        elif line.startswith("atom ="):
            m = re.match(r"atom =\s*(\d+)\s+type =\s*\d+\s+l =\s*(\d+)", line)
            if m:
                self._atom, self._dim = m.group(1), 2 * int(m.group(2)) + 1
                self._matrices[self._atom] = []  # overwrite the last SCF step
        elif self._atom is not None and line.startswith("spin component"):
            self._rows = []
        elif "occupancies and eigenvectors" in line:
            self._atom = None
        elif "Iteration" in line:
            self._scf, self._ediff = True, False
        elif "EDIFF is reached" in line:
            self._ediff = True
        elif line.strip() == "magnetization (x)":
            self._atom = None
            self._moments = []


def read_site_state(outcar):
    """State after the last ionic step in an OUTCAR (None: no site moments found)"""
    parser = SiteStateParser()
    with open(outcar, "r", errors="replace") as f:
        for line in f:
            parser.feed(line)
    return parser.state


def _flat(matrices):
    return [x for matrix in matrices for row in matrix for x in row]


def _largest_change(a, b):
    """(|a[i] - b[i]|, i) with the largest difference; None if one is not a number"""
    diff = [abs(x - y) for x, y in zip(a, b)]
    if not all(math.isfinite(d) for d in diff):
        return None
    largest = max(diff)
    return largest, diff.index(largest)


def compare_states(state, reference):
    """
    Largest changes between two states

    Returns
    -------
    changes: dict or None
        moment, moment_atom: largest change of a site moment (Bohr magneton) and its atom
        occupation, occupation_atom: the same for the elements of the onsite density
            matrices (None if neither state has any)
        None if the states cannot be compared
    """
    a, b = state["moments"], reference["moments"]
    ma, mb = state["matrices"], reference["matrices"]
    if len(a) == 0 or len(a) != len(b) or ma.keys() != mb.keys():
        return None
    moment = _largest_change(a, b)
    if moment is None:
        return None
    changes = {
        "moment": moment[0],
        "moment_atom": moment[1] + 1,
        "occupation": None,
        "occupation_atom": None,
    }
    for atom in ma:
        x, y = _flat(ma[atom]), _flat(mb[atom])
        if len(x) == 0 or len(x) != len(y):
            return None
        occupation = _largest_change(x, y)
        if occupation is None:
            return None
        if changes["occupation"] is None or occupation[0] > changes["occupation"]:
            changes.update(occupation=occupation[0], occupation_atom=int(atom))
    return changes


def is_unchanged(changes, moment_tol, occupation_tol):
    """Whether compare_states() found no change of the charge/spin state"""
    return (
        changes is not None
        and changes["moment"] <= moment_tol
        and (changes["occupation"] is None or changes["occupation"] <= occupation_tol)
    )


def _write(fname, text):
    # rename, so that nobody ever reads a half-written file
    with open(fname + ".tmp", "w") as f:
        f.write(text)
    os.replace(fname + ".tmp", fname)


def _remove(fname):
    try:
        os.remove(fname)
    except FileNotFoundError:
        pass


def write_reference(output_dir, state, moment_tol, occupation_tol, min_ionic_steps):
    """Allow abics_spinqa_watch to stop the next run in output_dir"""
    data = {
        "moment_tol": moment_tol,
        "occupation_tol": occupation_tol,
        "min_ionic_steps": min_ionic_steps,
        "state": state,
    }
    _write(os.path.join(output_dir, REFERENCE), json.dumps(data))


def clear(output_dir):
    """Remove the files left by the previous trial"""
    for name in (REFERENCE, UNCHANGED):
        _remove(os.path.join(output_dir, name))


def read_unchanged(output_dir):
    """Contents of UNCHANGED.json, or None if the run was not stopped by the watcher"""
    try:
        with open(os.path.join(output_dir, UNCHANGED)) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def energy_of_step(oszicar, ionic_step):
    """Energy (E0, as used by abICS) of an ionic step in an OSZICAR; None: not found"""
    try:
        with open(oszicar, "r", errors="replace") as f:
            for line in f:
                m = re.match(r"\s*(\d+)\s+F=.*?E0=\s*(\S+)", line)
                if m and int(m.group(1)) == ionic_step:
                    return float(m.group(2))
    except (OSError, ValueError):
        pass
    return None


class Watcher:
    """Follow the OUTCAR in the current directory while VASP is running"""

    def __init__(self):
        _remove(UNCHANGED)
        _remove("STOPCAR")
        self.reference = None
        if os.path.exists(REFERENCE):
            with open(REFERENCE) as f:
                self.reference = json.load(f)
        self.old = self._stat()  # OUTCAR of an earlier run, not to be read
        self._restart()

    def _restart(self):
        self.parser = SiteStateParser()
        self.offset = 0
        self.rest = b""

    @staticmethod
    def _stat():
        try:
            st = os.stat("OUTCAR")
        except FileNotFoundError:
            return None
        return st.st_ino, st.st_size, st.st_mtime_ns

    def check(self):
        """Read what is new in OUTCAR; return the changes if VASP should be stopped"""
        new = self._stat()
        if new is None or new == self.old:
            return None
        self.old = None
        if new[1] < self.offset:  # started again from the beginning
            self._restart()
        with open("OUTCAR", "rb") as f:
            f.seek(self.offset)
            data = f.read()
        self.offset += len(data)
        lines = (self.rest + data).split(b"\n")
        self.rest = lines.pop()
        ref = self.reference
        found = None
        for line in lines:
            n = self.parser.states
            self.parser.feed(line.decode(errors="replace"))
            if self.parser.states > n:
                found = None
                if not self.parser.converged:  # NELM reached: the state is not final
                    continue
                changes = compare_states(self.parser.state, ref["state"])
                if self.parser.states >= ref["min_ionic_steps"] and is_unchanged(
                    changes, ref["moment_tol"], ref["occupation_tol"]
                ):
                    found = {"ionic_step": self.parser.states, **changes}
        return found

    @staticmethod
    def stop(found):
        _write(UNCHANGED, json.dumps(found))
        _write("STOPCAR", "LABORT = .TRUE.\n")


def run_and_watch(command, interval=5.0):
    """
    Run command in the current directory and stop VASP if the state is unchanged.
    A problem with the check never stops the command. Returns its exit status.
    """
    watcher = None
    try:
        watcher = Watcher()
        if watcher.reference is None:
            watcher = None
    except Exception as e:
        print(f"abics_spinqa_watch: no check of this run: {e!r}", file=sys.stderr)

    process = subprocess.Popen(command)
    signal.signal(signal.SIGTERM, lambda *_: process.terminate())
    while True:
        try:
            status = process.wait(timeout=None if watcher is None else interval)
            return status if status >= 0 else 128 - status
        except subprocess.TimeoutExpired:
            pass
        try:
            found = watcher.check()
            if found is not None:
                watcher.stop(found)
                print(f"abics_spinqa_watch: unchanged, stopping VASP: {found}", file=sys.stderr)
                watcher = None
        except Exception as e:
            print(f"abics_spinqa_watch: check given up: {e!r}", file=sys.stderr)
            watcher = None


def main():
    p = argparse.ArgumentParser(
        prog="abics_spinqa_watch",
        description="Run VASP in DIR for abics_spinqa and stop it early if the charge/spin "
        "state is the same as before the trial ([sampling.spinQA.reject_unchanged]). "
        "Without that option it only runs the command.",
    )
    p.add_argument("--interval", type=float, default=5.0, help="seconds between checks")
    p.add_argument("dir", metavar="DIR", help="directory listed in rundirs.txt")
    p.add_argument("command", nargs=argparse.REMAINDER, metavar="COMMAND")
    args = p.parse_args()
    if not args.command:
        p.error("no command given")
    os.chdir(args.dir)
    sys.exit(run_and_watch(args.command, args.interval))


if __name__ == "__main__":
    main()
