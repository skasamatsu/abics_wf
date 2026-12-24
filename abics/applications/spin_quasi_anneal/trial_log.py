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

import csv
import gzip
import os
import shutil

from abics.applications.latgas_abinitio_interface.default_observer import (
    DefaultObserver,
)

import logging

logger = logging.getLogger("main")


class SpinQAObserver(DefaultObserver):
    """
    DefaultObserver that can also write one line per trial to trials.csv and keep
    compressed copies of solver output files in trials/ (both in the replica
    directory). It only reads the state of the calculation and draws no random numbers.
    With link_wavecar, WAVECAR.N is a symbolic link to the WAVECAR of an earlier step
    if the wave function has not changed since then (rejected trial).
    """

    columns = (
        "step",
        "trial_type",
        "atom",
        "species",
        "energy_before",
        "energy_trial",
        "accepted",
        "run_status",
        "ionic_steps",
        "scf_steps",
        "nelm_hits",
        "max_electron_error",
        "bad_scf_steps",
        "last_scf_bad",
        "early_rejected",
        # "setstate" trials only
        "target_state",
        "target_spin",
        "state_before",
        "state_after",
        "target_reached",
    )

    def __init__(
        self, *args, log_trials=False, keep_outputs=(), link_wavecar=False, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.link_wavecar = link_wavecar
        self.log_trials = log_trials
        self.keep_outputs = list(keep_outputs)

    def writefile(self, calc_state) -> None:
        if self.link_wavecar and self.write_wave:
            self.write_wave = False  # written below instead
            try:
                super().writefile(calc_state)
            finally:
                self.write_wave = True
            self._write_wavecar(calc_state.config.wavefunc)
        else:
            super().writefile(calc_state)
        # A problem with the log (full disk, ...) must not stop the sampling
        try:
            if self.log_trials:
                self._write_trial(calc_state)
            for name in self.keep_outputs:
                self._keep(name)
        except Exception as e:
            logger.warning(f"LPR: could not write the trial log: {e!r}")

    def _write_wavecar(self, wavefunc):
        name = f"WAVECAR.{self.lprintcount}"
        previous = f"WAVECAR.{self.lprintcount - 1}"
        # A link left by an interrupted run must not be written through
        if os.path.lexists(name):
            os.remove(name)
        try:
            same = os.path.getsize(previous) == len(wavefunc.wave_str)
            if same:
                with open(previous, "rb") as f:
                    same = f.read() == wavefunc.wave_str
        except OSError:  # no previous file, or a broken link
            same = False
        if same:
            # relative link to the file itself, not to another link
            os.symlink(os.path.basename(os.path.realpath(previous)), name)
        else:
            wavefunc.to_file(name)

    def _write_trial(self, calc_state):
        model = calc_state.model
        row = {"step": self.lprintcount}
        if model.last_trial is None:  # step 0: relaxation of the initial structure
            row.update(trial_type="initial", energy_trial=float(calc_state.energy))
        else:
            row.update(model.last_trial)
        row.update(model.last_run_status)
        for key, value in row.items():
            if isinstance(value, bool):
                row[key] = int(value)
            elif key == "max_electron_error" and value is not None:
                row[key] = f"{value:.1e}"
        new = not os.path.exists("trials.csv")
        with open("trials.csv", "a", newline="") as f:
            writer = csv.DictWriter(f, self.columns, restval="", lineterminator="\n")
            if new:
                writer.writeheader()
            writer.writerow(row)

    def _keep(self, name):
        source = os.path.join("output", name)
        if not os.path.exists(source):
            logger.warning(f"LPR: {source} not found, not kept")
            return
        os.makedirs("trials", exist_ok=True)
        target = os.path.join("trials", f"{name}.{self.lprintcount}.gz")
        with open(source, "rb") as fi, gzip.open(target, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo, 1024 * 1024)
