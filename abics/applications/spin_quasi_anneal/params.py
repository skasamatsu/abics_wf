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

from abics.exception import InputError

from .model_setup import DEFAULT_PERTURB_SPECIES, DEFAULT_TRIAL_WEIGHTS


class SpinQAParams:
    """
    Parameters of the spin quasi-annealing trial steps,
    read from the [sampling.spinQA] table of the input file.
    """

    def __init__(self):
        self.perturb_distance = 0.5
        self.moveinout_distance = 0.5
        self.perturb_species = list(DEFAULT_PERTURB_SPECIES)
        self.trial_weights = dict(DEFAULT_TRIAL_WEIGHTS)
        # directory of a finished VASP run to start from (None: the [config] structure)
        self.init_dir = None
        # [sampling.spinQA.reject_unchanged]; None: off
        self.reject_unchanged = None
        # [sampling.spinQA.log]: all off by default
        self.log_trials = False
        self.keep_outputs = []
        self.link_wavecar = False

    @classmethod
    def from_dict(cls, d):
        """
        Parameters
        ----------
        d: dict
            Contents of [sampling.spinQA]; may be empty or None.
        """
        params = cls()
        d = d or {}
        known = {
            "perturb_distance",
            "moveinout_distance",
            "perturb_species",
            "trial_weights",
            "init_dir",
            "reject_unchanged",
            "log",
        }
        unknown = set(d) - known
        if unknown:
            raise InputError(
                f"Unknown key(s) in [sampling.spinQA]: {sorted(unknown)}"
            )

        for key in ("perturb_distance", "moveinout_distance"):
            if key in d:
                val = d[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                    raise InputError(f'"{key}" must be a non-negative number')
                setattr(params, key, float(val))

        if "perturb_species" in d:
            sp = d["perturb_species"]
            if (
                not isinstance(sp, list)
                or len(sp) == 0
                or not all(isinstance(s, str) for s in sp)
            ):
                raise InputError('"perturb_species" must be a non-empty list of str')
            params.perturb_species = list(sp)

        if "trial_weights" in d:
            tw = d["trial_weights"]
            if not isinstance(tw, dict):
                raise InputError('"trial_weights" must be a table')
            bad = set(tw) - set(DEFAULT_TRIAL_WEIGHTS)
            if bad:
                raise InputError(
                    f'Unknown trial type(s) in "trial_weights": {sorted(bad)}; '
                    f"allowed: {list(DEFAULT_TRIAL_WEIGHTS)}"
                )
            weights = {k: 0.0 for k in DEFAULT_TRIAL_WEIGHTS}
            for k, v in tw.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                    raise InputError(f'weight of "{k}" must be a non-negative number')
                weights[k] = float(v)
            if sum(weights.values()) <= 0.0:
                raise InputError('"trial_weights" must have a positive total')
            params.trial_weights = weights

        if "init_dir" in d:
            if not isinstance(d["init_dir"], str) or not d["init_dir"]:
                raise InputError('"init_dir" must be the name of a directory')
            params.init_dir = d["init_dir"]

        if "reject_unchanged" in d:
            params.reject_unchanged = cls._reject_unchanged(d["reject_unchanged"])
            if (
                params.reject_unchanged is not None
                and params.trial_weights["spinflip"] > 0.0
            ):
                raise InputError('"reject_unchanged" cannot be used with "spinflip" trials')

        if "log" in d:
            log = d["log"]
            if not isinstance(log, dict):
                raise InputError('"log" must be a table')
            bad = set(log) - {"trials", "keep_outputs", "link_wavecar"}
            if bad:
                raise InputError(
                    f"Unknown key(s) in [sampling.spinQA.log]: {sorted(bad)}"
                )
            trials = log.get("trials", False)
            if not isinstance(trials, bool):
                raise InputError('"trials" must be true or false')
            keep = log.get("keep_outputs", [])
            if not isinstance(keep, list) or not all(
                isinstance(s, str) and s not in ("", ".", "..") and "/" not in s
                for s in keep
            ):
                raise InputError('"keep_outputs" must be a list of file names')
            link = log.get("link_wavecar", False)
            if not isinstance(link, bool):
                raise InputError('"link_wavecar" must be true or false')
            params.link_wavecar = link
            params.log_trials = trials
            params.keep_outputs = list(keep)

        return params

    @staticmethod
    def _reject_unchanged(d):
        name = "[sampling.spinQA.reject_unchanged]"
        if not isinstance(d, dict):
            raise InputError('"reject_unchanged" must be a table')
        values = {"moment_tol": 0.2, "occupation_tol": 0.3, "min_ionic_steps": 1}
        bad = set(d) - set(values) - {"enabled"}
        if bad:
            raise InputError(f"Unknown key(s) in {name}: {sorted(bad)}")
        enabled = d.get("enabled", False)
        if not isinstance(enabled, bool):
            raise InputError(f'"enabled" in {name} must be true or false')
        for key in ("moment_tol", "occupation_tol"):
            val = d.get(key, values[key])
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not val > 0:
                raise InputError(f'"{key}" in {name} must be a positive number')
            values[key] = float(val)
        val = d.get("min_ionic_steps", values["min_ionic_steps"])
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise InputError(f'"min_ionic_steps" in {name} must be a positive integer')
        values["min_ionic_steps"] = val
        return values if enabled else None

    def __repr__(self):
        return (
            f"SpinQAParams(perturb_distance={self.perturb_distance}, "
            f"moveinout_distance={self.moveinout_distance}, "
            f"perturb_species={self.perturb_species}, "
            f"trial_weights={self.trial_weights}, "
            f"init_dir={self.init_dir!r}, "
            f"reject_unchanged={self.reject_unchanged}, "
            f"log_trials={self.log_trials}, "
            f"keep_outputs={self.keep_outputs}, "
            f"link_wavecar={self.link_wavecar})"
        )
