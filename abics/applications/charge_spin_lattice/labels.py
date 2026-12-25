# ab-Initio Configuration Sampling tool kit (abICS)
"""State labels of transition-metal sites, and their assignment from on-site occupation matrices.

A label is element + oxidation state + "." + 2S + spin direction, e.g. "Ni+2.2u" (Ni2+, S = 1, up),
"Co+3.0n" (Co3+, S = 0; "n" = no moment). An orbital counts as occupied when the eigenvalue of the on-site
occupation matrix of its spin channel exceeds a threshold, chosen per element (inside the gap of the
eigenvalue distribution where there is one). The oxidation state is the group number minus the number of
occupied d orbitals; the direction is the sign of the site moment.
"""
from __future__ import annotations

import re

import numpy as np

from abics.exception import InputError

# periodic-table group = number of valence electrons counted for the oxidation state
GROUP = {
    "Sc": 3, "Ti": 4, "V": 5, "Cr": 6, "Mn": 7, "Fe": 8, "Co": 9, "Ni": 10, "Cu": 11,
    "Y": 3, "Zr": 4, "Nb": 5, "Mo": 6, "Tc": 7, "Ru": 8, "Rh": 9, "Pd": 10, "Ag": 11,
    "Hf": 4, "Ta": 5, "W": 6, "Re": 7, "Os": 8, "Ir": 9, "Pt": 10, "Au": 11,
}  # fmt: skip
_LABEL = re.compile(r"^([A-Z][a-z]?)([+-]\d+)\.(\d+)([udn])$")
_FLIP = {"u": "d", "d": "u", "n": "n"}


def parse_label(label: str) -> tuple[str, int, int, str]:
    """(element, oxidation state, 2S, direction) of a label."""
    m = _LABEL.match(label)
    if m is None:
        raise InputError("not a state label: {!r}".format(label))
    return m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)


def make_label(element: str, oxidation: int, two_s: int, up: bool = True) -> str:
    return "{}{:+d}.{}{}".format(element, oxidation, two_s, "n" if two_s == 0 else "u" if up else "d")


def flip_label(label: str) -> str:
    """The label with the spin reversed."""
    return label[:-1] + _FLIP[label[-1]]


def state_key(label: str) -> str:
    """The label without the spin direction, e.g. "Ni+2.2"."""
    return label[:-1]


def label_charge(label: str) -> int:
    return parse_label(label)[1]


def signed_two_s(label: str) -> int:
    _, _, two_s, d = parse_label(label)
    return two_s if d == "u" else -two_s if d == "d" else 0


def classify_site(element: str, matrices, moment: float, threshold: float) -> str:
    """Label of a site from its two occupation matrices (spin up, spin down) and its moment."""
    n = [int((np.linalg.eigvalsh((np.asarray(m) + np.asarray(m).T) / 2) > threshold).sum()) for m in matrices[:2]]
    return make_label(element, GROUP[element] - n[0] - n[1], abs(n[0] - n[1]), moment > 0)


def read_outcar(fname: str, l: int = 2) -> tuple[dict[int, list[np.ndarray]], dict[int, float]]:
    """Last on-site occupation matrices (atom number from 1 -> [up, down]) and last site moments of a VASP
    OUTCAR written with LDAUPRINT >= 1.

    While occupation matrix control is on (OCCEXT = 1), OUTCAR prints the imposed matrices, not the ones the
    calculation has: use the moments to see the state in that case.
    """
    with open(fname) as f:
        lines = f.read().split("\n")
    dim = 2 * l + 1
    mats: dict[int, list[np.ndarray]] = {}
    mom: dict[int, float] = {}
    head = re.compile(r"atom =\s*(\d+)\s+type =\s*\d+\s+l =\s*{}\b".format(l))
    for i, line in enumerate(lines):
        m = head.match(line)
        if m and i + 2 < len(lines) and "onsite density matrix" in lines[i + 2]:
            j, ms = i + 3, []
            while len(ms) < 2 and j < len(lines):
                if lines[j].startswith("spin component"):
                    ms.append(np.array([[float(x) for x in lines[j + 2 + k].split()] for k in range(dim)]))
                    j += dim + 1
                j += 1
            if len(ms) == 2:
                mats[int(m.group(1))] = ms
        elif line.strip() == "magnetization (x)":
            j = i + 4
            while j < len(lines) and lines[j].split() and lines[j].split()[0].isdigit():
                t = lines[j].split()
                mom[int(t[0])] = float(t[-1])
                j += 1
    return mats, mom


def labels_from_outcar(fname: str, elements: dict[int, str], thresholds: dict[str, float]) -> dict[int, str]:
    """Labels of the atoms listed in elements (atom number from 1 -> element) from the last matrices and moments."""
    mats, mom = read_outcar(fname)
    try:
        return {a: classify_site(el, mats[a], mom[a], thresholds[el]) for a, el in elements.items()}
    except KeyError as e:
        raise InputError("{}: no occupation matrix, moment or threshold for {}".format(fname, e))
