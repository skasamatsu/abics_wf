"""
Tests of the "setstate" trial step of LPR (preset occupation matrices imposed on one
atom by occupation matrix control, then released), with a mock in place of VASP.
"""

import csv
import json
import os

import numpy as np
import pytest
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar

from abics.applications.spin_quasi_anneal.model_setup import (
    nearest_state,
    state_candidates,
)
from abics.applications.spin_quasi_anneal.params import SpinQAParams, read_occupation_pool
from abics.exception import InputError

from .test_spinqa_loop import L, abics, make_baseinput, make_params

INCAR = "ISTART = 1\nISPIN = 2\nLORBIT = 10\nLDAUPRINT = 1\nALGO = All\n"


def diag(*values):
    return np.diag(values).tolist()


# majority, minority
HIGH = [diag(1, 1, 1, 1, 1), diag(1, 1, 1, 0, 0)]  # d8, 2 unpaired
LOW = [diag(1, 1, 1, 1, 0), diag(1, 1, 1, 1, 0)]  # d8, none
D7 = [diag(1, 1, 1, 1, 0), diag(1, 1, 1, 0, 0)]  # d7, 1 unpaired
STATES = {"high": HIGH, "low": LOW, "d7": D7}


def write_pool(fname="pool.toml", states=STATES, species="Ni"):
    with open(fname, "w") as f:
        for label, (majority, minority) in states.items():
            f.write(f'[[{species}]]\nlabel = "{label}"\n')
            f.write(f"majority = {majority}\nminority = {minority}\n\n")
    return fname


def test_read_pool(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pool = read_occupation_pool(write_pool())
    assert list(pool) == ["Ni"]
    assert [label for label, _ in pool["Ni"]] == ["high", "low", "d7"]
    assert pool["Ni"][2][1] == D7
    p = SpinQAParams.from_dict(
        {"trial_weights": {"setstate": 1.0}, "occupation_pool": {"file": "pool.toml"}}
    )
    assert p.occupation_pool["same_tol"] == 0.3 and p.occupation_pool["spin"] == "random"
    assert p.constrained_algo == "Normal" and p.release_algo == "Normal"
    assert p.trial_weights == {"perturb": 0.0, "moveinout": 0.0, "spinflip": 0.0, "setstate": 1.0}


@pytest.mark.parametrize(
    "text, message",
    [
        ('[[Ni]]\nlabel = "a"\nmajority = [[1.0]]\n', "must have"),
        ('[[Ni]]\nlabel = "a"\nmajority = [[1.0, 0.0]]\nminority = [[1.0]]\n', "square"),
        ('[[Ni]]\nlabel = "a"\nmajority = [[1.0]]\nminority = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]\n', "differ in size"),
        ('[[Ni]]\nlabel = "a"\nmajority = [[1.0]]\nminority = [[1.0]]\n' * 2, "used once"),
        ("Ni = 1\n", "array of tables"),
        ("", "no state"),
    ],
)
def test_read_pool_errors(tmp_path, monkeypatch, text, message):
    monkeypatch.chdir(tmp_path)
    with open("pool.toml", "w") as f:
        f.write(text)
    with pytest.raises(InputError, match=message):
        read_occupation_pool("pool.toml")


def test_params_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_pool()
    with pytest.raises(InputError, match="need"):
        SpinQAParams.from_dict({"trial_weights": {"setstate": 1.0}})
    with pytest.raises(InputError, match="no state for any"):
        SpinQAParams.from_dict(
            {
                "trial_weights": {"setstate": 1.0},
                "perturb_species": ["Mn"],
                "occupation_pool": {"file": "pool.toml"},
            }
        )
    for bad in ({"file": "pool.toml", "spin": "up"}, {"file": "pool.toml", "same_tol": -1}, {"file": "pool.toml", "algo": 1}, {"file": "none.toml"}, {"same_tol": 0.3}):
        with pytest.raises(InputError):
            SpinQAParams.from_dict({"occupation_pool": bad})


def test_state_candidates():
    pool = [(label, m) for label, m in STATES.items()]
    # present state: "high" with the majority spin in component 2
    current = HIGH[::-1]
    found = state_candidates(pool, current, 0.3)
    assert [(label, majority) for label, majority, _ in found] == [
        ("high", 1),
        ("low", 1),
        ("low", 2),
        ("d7", 1),
        ("d7", 2),
    ]
    assert np.array_equal(found[0][2], HIGH) and np.array_equal(found[4][2], D7[::-1])
    # a state slightly different from a preset counts as that preset
    near = (np.array(current) + 0.2).tolist()
    assert len(state_candidates(pool, near, 0.3)) == 5
    assert len(state_candidates(pool, near, 0.1)) == 6
    # "keep": the majority spin stays in component 2, so "high" is not offered at all
    assert [(label, majority) for label, majority, _ in state_candidates(pool, current, 0.3, "keep")] == [("low", 2), ("d7", 2)]
    assert nearest_state(pool, near)[:2] == ("high", 2)
    assert nearest_state(pool, near)[2] == pytest.approx(0.2)
    assert nearest_state(pool, [[[1.0]], [[1.0]]]) is None


def occ_block(matrices):
    text = ""
    for atom, (up, down) in enumerate(matrices, 1):
        text += f"atom ={atom:4d}  type =  1  l = 2\n \n onsite density matrix\n \n"
        for n, m in ((1, up), (2, down)):
            text += f"spin component  {n}\n \n"
            for row in m:
                text += "".join("%8.4f" % x for x in row) + "\n"
            text += " \n"
        text += " occupancies and eigenvectors\n \n"
    return text


def moment_block(moments):
    text = " magnetization (x)\n \n# of ion       s       p       d       tot\n" + "-" * 42 + "\n"
    for i, m in enumerate(moments):
        text += "%5d %12.3f%8.3f%8.3f%8.3f\n" % (i + 1, 0.0, 0.0, m, m)
    return text + "-" * 42 + "\ntot %15.3f%8.3f%8.3f%8.3f\n \n" % (0, 0, sum(moments), sum(moments))


def read_occmatrix(fname):
    lines = open(fname).read().split("\n")
    assert lines[0].strip() == "1"
    atom, l, nspin = (int(x) for x in lines[1].split())
    assert (l, nspin) == (2, 2)
    assert lines[2].split()[:2] == ["spin", "component"] and lines[8].split()[:2] == ["spin", "component"]
    up = [[float(x) for x in line.split()] for line in lines[3:8]]
    down = [[float(x) for x in line.split()] for line in lines[9:14]]
    return atom, [up, down]


def mock_vasp(workdir, unstable=()):
    """The 4 Ni atoms keep their occupation matrices (stored in WAVECAR) unless they are
    imposed through OCCMATRIX; a state in `unstable` falls back to "high" when free."""
    incar = Incar.from_file(os.path.join(workdir, "INCAR"))
    st = Structure.from_file(os.path.join(workdir, "POSCAR"))
    assert [s.species_string for s in st] == ["Ni"] * 4 + ["O"] * 4
    wavecar = os.path.join(workdir, "WAVECAR")
    if os.path.exists(wavecar):
        matrices = json.load(open(wavecar))
    else:
        matrices = [HIGH] * 4
    constrained = int(incar.get("OCCEXT", 0)) == 1
    if constrained:
        atom, imposed = read_occmatrix(os.path.join(workdir, "OCCMATRIX"))
        matrices[atom - 1] = imposed
    else:
        for i, m in enumerate(matrices):
            for label in unstable:
                if np.allclose(m, STATES[label]) or np.allclose(m, STATES[label][::-1]):
                    matrices[i] = HIGH
    moments = [float(np.trace(up) - np.trace(down)) for up, down in matrices]
    energy = -50.0 + sum(0.1 * abs(m) + 0.01 * i * m for i, m in enumerate(moments))
    if constrained:
        energy += 1000.0  # must never be used
    with open(wavecar, "w") as f:
        json.dump(matrices, f)
    st.to(fmt="poscar", filename=os.path.join(workdir, "CONTCAR"))
    with open(os.path.join(workdir, "OUTCAR"), "w") as f:
        f.write("----- Iteration      1(   1)  -----\n" + occ_block(matrices))
        f.write("----- aborting loop because EDIFF is reached -----\n" + moment_block(moments + [0.0] * 4))
        f.write(" reached required accuracy - stopping structural energy minimisation\n")
        f.write(moment_block(moments + [0.0] * 4))
        f.write(" General timing and accounting informations for this job:\n")
    oszicar = os.path.join(workdir, "OSZICAR")
    with open(oszicar, "w") as f:
        f.write("       N       E    dE    d eps   ncg   rms\n")
        f.write("DAV:   1    -0.1E+02   -0.1E+02   -0.1E+02   100   0.1E+01\n")
        f.write("   1 F= %.8E E0= %.8E  d E =0.0  mag=     1.0000\n" % (energy, energy))
    t = os.stat(os.path.join(workdir, "INCAR")).st_mtime + 1
    os.utime(oszicar, (t, t))
    return constrained, matrices, energy


def setup(extra=None, **pool):
    make_baseinput(INCAR)
    write_pool()
    spinqa = {
        "trial_weights": {"setstate": 1.0},
        "occupation_pool": {"file": "pool.toml", **pool},
        "log": {"trials": True},
    }
    spinqa.update(extra or {})
    return make_params(**spinqa)


def nsteps_done():
    return sum(1 for line in open("0/obs.dat") if not line.startswith("#"))


def test_loop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    params = setup()
    abics(params)  # input of step 0
    constrained, matrices, e0 = mock_vasp("0/output")
    assert not constrained
    current, pending = matrices, None  # of the present configuration, of the last trial
    for trial in range(1, 7):
        abics(params)  # (collect the last trial and) prepare the constrained run
        assert nsteps_done() == trial
        if pending is not None and list(csv.DictReader(open("0/trials.csv")))[-1]["accepted"] == "1":
            current = pending
        before = [np.array(m) for m in current]
        incar = Incar.from_file("0/output/INCAR")
        assert incar["OCCEXT"] == 1 and incar["ALGO"] == "Normal"
        atom, imposed = read_occmatrix("0/output/OCCMATRIX")
        assert 1 <= atom <= 4
        # different from the present state of that atom, and one of the presets
        assert np.abs(np.array(imposed) - before[atom - 1]).max() > 0.3
        assert any(
            np.allclose(imposed, m) or np.allclose(imposed, m[::-1]) for m in STATES.values()
        )
        constrained, matrices, _ = mock_vasp("0/output")
        assert constrained
        abics(params)  # prepare the free run from the constrained one
        assert nsteps_done() == trial  # no Metropolis test in between
        incar = Incar.from_file("0/output/INCAR")
        assert incar.get("OCCEXT", 0) == 0 and incar["ALGO"] == "Normal"
        assert not os.path.exists("0/output/OCCMATRIX")
        assert json.load(open("0/output/WAVECAR")) == matrices  # starts from the constrained state
        constrained, after, energy = mock_vasp("0/output")
        assert not constrained and after == matrices
        pending = after
    abics(params)
    rows = list(csv.DictReader(open("0/trials.csv")))
    assert [r["trial_type"] for r in rows] == ["initial"] + ["setstate"] * 6
    energy_now = e0
    for r in rows[1:]:
        assert r["species"] == "Ni" and r["target_state"] in STATES and r["target_spin"] in ("1", "2")
        assert r["state_after"] == r["target_state"] and r["target_reached"] == "1"
        assert float(r["energy_before"]) == pytest.approx(energy_now)
        assert float(r["energy_trial"]) < 0.0  # never the energy of the constrained run
        if r["accepted"] == "1":
            energy_now = float(r["energy_trial"])
    assert rows[1]["state_before"] == "high"
    assert {r["accepted"] for r in rows[1:]} == {"0", "1"}


def test_algo(tmp_path, monkeypatch):
    """ALGO of the constrained and of the free run are taken from the input"""
    monkeypatch.chdir(tmp_path)
    params = setup({"constrained_algo": "Damp", "release_algo": "Fast", "constrained_incar": {"EDIFFG": -0.2, "IBRION": 1}})
    abics(params)
    mock_vasp("0/output")
    abics(params)
    assert Incar.from_file("0/output/INCAR")["ALGO"] == "Damp"
    incar = Incar.from_file("0/output/INCAR")
    assert incar["EDIFFG"] == -0.2 and incar["IBRION"] == 1
    mock_vasp("0/output")
    abics(params)
    assert Incar.from_file("0/output/INCAR")["ALGO"] == "Fast"
    incar = Incar.from_file("0/output/INCAR")
    assert "EDIFFG" not in incar and "IBRION" not in incar  # as in the base INCAR
    with pytest.raises(InputError, match="release_algo"):
        SpinQAParams.from_dict({"release_algo": 1})
    for bad in ({"ALGO": "Damp"}, {"ibrion": 1}, {"OCCEXT": 0}):
        with pytest.raises(InputError, match="constrained_incar"):
            SpinQAParams.from_dict({"constrained_incar": bad})


def test_unstable_state(tmp_path, monkeypatch):
    """A state that does not survive without the constraint is reported as such"""
    monkeypatch.chdir(tmp_path)
    params = setup()
    abics(params)
    mock_vasp("0/output")
    for _ in range(4):
        abics(params)
        mock_vasp("0/output")
        abics(params)
        mock_vasp("0/output", unstable=("low", "d7"))
    abics(params)
    rows = list(csv.DictReader(open("0/trials.csv")))[1:]
    for r in rows:
        if r["target_state"] == "high":  # the same state with the spin reversed
            assert r["state_after"] == "high" and r["target_reached"] == "1"
        else:
            assert r["state_after"] == "high" and r["target_reached"] == "0"
    assert any(r["target_state"] != "high" for r in rows)


def test_with_reject_unchanged(tmp_path, monkeypatch):
    """The watcher has nothing to compare in the constrained run, and stops the free one"""
    monkeypatch.chdir(tmp_path)
    params = setup(extra={"reject_unchanged": {"enabled": True}})
    abics(params)
    mock_vasp("0/output")
    abics(params)
    assert os.path.exists("0/output/OCCMATRIX")
    assert not os.path.exists("0/output/REFERENCE_STATE.json")
    mock_vasp("0/output")
    abics(params)
    reference = json.load(open("0/output/REFERENCE_STATE.json"))["state"]
    assert np.allclose(reference["matrices"]["1"], HIGH)  # the state before the trial
    mock_vasp("0/output", unstable=("low", "d7"))
    with open("0/output/UNCHANGED.json", "w") as f:  # as abics_spinqa_watch would
        json.dump({"ionic_step": 1, "moment": 0.0, "occupation": 0.0}, f)
    abics(params)
    rows = list(csv.DictReader(open("0/trials.csv")))
    assert rows[1]["early_rejected"] == "1" and rows[1]["accepted"] == "0"
    # the next trial is prepared from the unchanged configuration
    assert os.path.exists("0/output/OCCMATRIX")
    assert not os.path.exists("0/output/REFERENCE_STATE.json")


def test_needs_matrices(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_baseinput("ISTART = 1\nISPIN = 2\nLORBIT = 10\n")
    write_pool()
    params = make_params(trial_weights={"setstate": 1.0}, occupation_pool={"file": "pool.toml"})
    with pytest.raises(InputError, match="LDAUPRINT"):
        from abics.scripts.main_spinqa import main_spinqa

        main_spinqa(params)
