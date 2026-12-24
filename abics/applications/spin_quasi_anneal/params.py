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


def read_occupation_pool(fname):
    """
    Preset occupation matrices for "setstate" trials, from a TOML file with one array
    of tables per species:

        [[Ni]]
        label = "Ni3+ S=1/2"
        majority = [[...], ...]    # (2l+1) x (2l+1), as printed by VASP (LDAUPRINT)
        minority = [[...], ...]

    Returns
    -------
    states: dict
        {species: [(label, [majority, minority]), ...]}, matrices as nested lists
    """
    import toml

    try:
        d = toml.load(fname)
    except (OSError, toml.TomlDecodeError) as e:
        raise InputError(f"Could not read the occupation pool {fname}: {e}")
    states = {}
    for species, entries in d.items():
        if not isinstance(entries, list) or not entries:
            raise InputError(f"{fname}: [[{species}]] must be an array of tables")
        states[species] = []
        labels = set()
        for n, entry in enumerate(entries, 1):
            where = f"{fname}: entry {n} of {species}"
            if not isinstance(entry, dict) or set(entry) != {"label", "majority", "minority"}:
                raise InputError(f'{where} must have "label", "majority" and "minority"')
            label = entry["label"]
            if not isinstance(label, str) or not label or label in labels:
                raise InputError(f'{where}: "label" must be a text used once per species')
            labels.add(label)
            matrices = []
            for key in ("majority", "minority"):
                m = entry[key]
                size = len(m) if isinstance(m, list) else 0
                if size not in (1, 3, 5, 7) or not all(
                    isinstance(row, list)
                    and len(row) == size
                    and all(
                        isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) < 10
                        for x in row
                    )
                    for row in m
                ):
                    raise InputError(
                        f'{where}: "{key}" must be a square matrix of numbers with '
                        "2l+1 rows"
                    )
                matrices.append([[float(x) for x in row] for row in m])
            if len(matrices[0]) != len(matrices[1]):
                raise InputError(f"{where}: the two matrices differ in size")
            states[species].append((label, matrices))
    if not states:
        raise InputError(f"{fname}: no state found")
    return states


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
        # [sampling.spinQA.occupation_pool]; None: no "setstate" trials
        self.occupation_pool = None
        # ALGO of the two VASP runs of a "spinflip" or "setstate" trial: with the
        # occupation matrices imposed, and after the constraint is released
        self.constrained_algo = "Normal"
        self.release_algo = "Normal"
        # [sampling.spinQA.constrained_incar]: INCAR tags of the run with the imposed
        # matrices only (e.g. IBRION, POTIM, EDIFFG, NSW); others as in the base INCAR
        self.constrained_incar = {}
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
            "occupation_pool",
            "constrained_algo",
            "release_algo",
            "constrained_incar",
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

        for key in ("constrained_algo", "release_algo"):
            if key in d:
                if not isinstance(d[key], str) or not d[key].strip():
                    raise InputError(f'"{key}" must be a value of the INCAR tag ALGO')
                setattr(params, key, d[key].strip())
        if "constrained_incar" in d:
            t = d["constrained_incar"]
            if not isinstance(t, dict):
                raise InputError('"constrained_incar" must be a table of INCAR tags')
            fixed = {"ALGO": "constrained_algo", "OCCEXT": None, "ISTART": None, "MAGMOM": None}
            for k in t:
                if not isinstance(k, str) or k != k.upper():
                    raise InputError(f'"constrained_incar": write the INCAR tag {k!r} in capitals')
                if k in fixed:
                    raise InputError(
                        f'"constrained_incar": {k} is set by abICS'
                        + (f'; use "{fixed[k]}"' if fixed[k] else "")
                    )
            params.constrained_incar = dict(t)
        if "occupation_pool" in d:
            params.occupation_pool = cls._occupation_pool(d["occupation_pool"])
        if params.trial_weights["setstate"] > 0.0:
            if params.occupation_pool is None:
                raise InputError(
                    '"setstate" trials need [sampling.spinQA.occupation_pool]'
                )
            if not set(params.occupation_pool["states"]) & set(params.perturb_species):
                raise InputError(
                    "The occupation pool has no state for any of the species in "
                    f'"perturb_species" ({params.perturb_species})'
                )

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
    def _occupation_pool(d):
        name = "[sampling.spinQA.occupation_pool]"
        if not isinstance(d, dict):
            raise InputError('"occupation_pool" must be a table')
        bad = set(d) - {"file", "same_tol", "spin"}
        if bad:
            raise InputError(f"Unknown key(s) in {name}: {sorted(bad)}")
        fname = d.get("file")
        if not isinstance(fname, str) or not fname:
            raise InputError(f'"file" in {name} must be the name of a file')
        same_tol = d.get("same_tol", 0.3)
        if isinstance(same_tol, bool) or not isinstance(same_tol, (int, float)) or same_tol < 0:
            raise InputError(f'"same_tol" in {name} must be a non-negative number')
        spin = d.get("spin", "random")
        if spin not in ("random", "keep"):
            raise InputError(f'"spin" in {name} must be "random" or "keep"')
        return {
            "file": fname,
            "same_tol": float(same_tol),
            "spin": spin,
            "states": read_occupation_pool(fname),
        }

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
            f"occupation_pool={None if self.occupation_pool is None else self.occupation_pool['file']!r}, "
            f"log_trials={self.log_trials}, "
            f"keep_outputs={self.keep_outputs}, "
            f"link_wavecar={self.link_wavecar})"
        )
