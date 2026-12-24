"""
Tests of the early rejection of LPR trials that stay in the same charge/spin state
([sampling.spinQA.reject_unchanged] and abics_spinqa_watch), with a stand-in for VASP.
"""

import csv
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
from pymatgen.core import Structure

from abics.applications.spin_quasi_anneal import unchanged
from abics.applications.spin_quasi_anneal.params import SpinQAParams
from abics.exception import InputError
from abics.scripts.main_spinqa import main_spinqa

from . import fake_vasp as fake
from .fake_vasp import full_outcar, scf_block
from .test_spinqa_loop import abics, make_baseinput, make_params

INCAR = "ISTART = 1\nISPIN = 2\nLORBIT = 10\nLDAUPRINT = 1\n"
A = [2.0, -2.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0]  # site moments (4 Ni, 4 O)
B = [2.0, 2.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0]
NEAR_A = [1.9, -1.95, 2.0, -2.0, 0.05, 0.0, 0.0, 0.0]


FAKE = [sys.executable, fake.__file__]


def watch(states, energy=-50.0, sleep=0.02, cwd=".", command=None, unconverged=()):
    """Run the stand-in under abics_spinqa_watch; returns (exit status, ionic steps)"""
    with open(os.path.join(cwd, "plan.json"), "w") as f:
        plan = {"states": states, "energy": energy, "sleep": sleep}
        json.dump({**plan, "unconverged": list(unconverged)}, f)
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(unchanged.__file__))
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(root)) + ":" + env.get("PYTHONPATH", "")
    p = subprocess.run(
        [sys.executable, unchanged.__file__, "--interval", "0.02", cwd] + (command or FAKE),
        env=env,
    )
    path = os.path.join(cwd, "OSZICAR")
    return p.returncode, open(path).read().count("F=") if os.path.exists(path) else 0


@pytest.fixture
def rundir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Structure(np.eye(3) * 4, ["Ni"], [[0, 0, 0]]).to(fmt="poscar", filename="POSCAR")
    (tmp_path / "INCAR").write_text(INCAR)
    return tmp_path


def reference(moments=A, min_ionic_steps=1):
    (open("ref.OUTCAR", "w")).write(full_outcar([moments]))
    unchanged.write_reference(".", unchanged.read_site_state("ref.OUTCAR"), 0.2, 0.3, min_ionic_steps)


def test_parser(tmp_path):
    fname = tmp_path / "OUTCAR"
    fname.write_text(full_outcar([B, A]))
    parser = unchanged.SiteStateParser()
    for line in fname.read_text().splitlines():
        parser.feed(line)
    assert parser.states == 2
    state = unchanged.read_site_state(fname)
    assert state["moments"] == A
    assert sorted(state["matrices"]) == ["1", "2", "3", "4"]
    m = np.array(state["matrices"]["2"])
    assert m.shape == (2, 5, 5)
    assert np.allclose(np.diagonal(m[0]), 0.3) and np.allclose(np.diagonal(m[1]), 0.7)
    assert m[0, 0, 1] == -0.001
    fname.write_text(scf_block(1, 1, A))  # no moments: LORBIT not set
    assert unchanged.read_site_state(fname) is None


def test_compare(tmp_path):
    def state(moments, shift=0.0):
        (tmp_path / "OUTCAR").write_text(full_outcar([moments], shift))
        return unchanged.read_site_state(tmp_path / "OUTCAR")

    def same(a, b):
        return unchanged.is_unchanged(unchanged.compare_states(a, b), 0.2, 0.3)

    ref = state(A)
    c = unchanged.compare_states(state(B), ref)
    assert (c["moment"], c["moment_atom"], c["occupation_atom"]) == (4.0, 2, 2)
    assert c["occupation"] == pytest.approx(0.4)
    assert same(state(NEAR_A), ref)
    assert not same(state(B), ref)
    # another orbital occupation with the same moment is a change
    assert not same(state(A, shift=0.35), ref)
    # what cannot be compared is never "unchanged"
    assert unchanged.compare_states(state(A[:7]), ref) is None
    assert not same(state([float("nan")] + A[1:]), ref)
    assert not same({"moments": A, "matrices": {}}, ref)
    # moments alone (no LDAUPRINT)
    a = {"moments": A, "matrices": {}}
    assert same(a, a) and not same({"moments": B, "matrices": {}}, a)


@pytest.mark.parametrize(
    "states, min_ionic_steps, stopped_after",
    [
        ([NEAR_A] * 8, 1, 1),
        ([B, B, NEAR_A] + [NEAR_A] * 6, 1, 3),  # comes back to the old state
        ([NEAR_A] * 9, 3, 3),
        ([B] * 4, 1, None),
        ([NEAR_A, NEAR_A, B, B], 4, None),
    ],
)
def test_watch(rundir, states, min_ionic_steps, stopped_after):
    reference(min_ionic_steps=min_ionic_steps)
    status, steps = watch(states)
    assert status == 0
    found = unchanged.read_unchanged(".")
    if stopped_after is None:
        assert found is None and steps == len(states)
    else:
        assert found["ionic_step"] == stopped_after
        assert stopped_after <= steps < len(states)
    assert not os.path.exists("STOPCAR")


@pytest.mark.parametrize(
    "unconverged, stopped_after", [([1], 2), ([1, 2, 4], 3), (range(1, 9), None)]
)
def test_watch_unconverged(rundir, unconverged, stopped_after):
    """An ionic step that used all NELM steps is never a reason to stop"""
    reference()
    status, steps = watch([NEAR_A] * 8, unconverged=unconverged)
    found = unchanged.read_unchanged(".")
    assert status == 0
    if stopped_after is None:
        assert found is None and steps == 8
    else:
        assert found["ionic_step"] == stopped_after and steps < 8


def test_energy_of_step(tmp_path):
    f = tmp_path / "OSZICAR"
    f.write_text(
        "DAV:  12    -0.1E+04   -0.1E-05\n"
        "   1 F= -.11040399E+04 E0= -.11040118E+04  d E =-.110404E+04  mag=    10.0000\n"
        "   2 F= -.75050593E+03 E0= -.75046745E+03  d E =0.353534E+03  mag=     8.0026\n"
    )
    assert unchanged.energy_of_step(f, 1) == pytest.approx(-1104.0118)
    assert unchanged.energy_of_step(f, 3) is None
    assert unchanged.energy_of_step(tmp_path / "none", 1) is None


def test_watch_leftovers(rundir):
    """Files of an earlier run must not lead to a decision"""
    reference()
    (rundir / "OUTCAR").write_text(full_outcar([A]))
    (rundir / "UNCHANGED.json").write_text("{}")
    (rundir / "STOPCAR").write_text("LABORT = .TRUE.\n")
    status, steps = watch([B] * 3, sleep=0.05)
    assert (status, steps) == (0, 3)
    assert unchanged.read_unchanged(".") is None


def test_watch_only_runs(rundir):
    """No reference or a broken one: the command is just run"""
    assert watch([A] * 3) == (0, 3)
    (rundir / "REFERENCE_STATE.json").write_text("{")
    assert watch([A] * 3) == (0, 3)
    reference(moments=A[:7])
    assert watch([A] * 3) == (0, 3)
    assert unchanged.read_unchanged(".") is None
    reference()
    assert watch([], command=[sys.executable, "-c", "raise SystemExit(7)"])[0] == 7


def test_watch_terminate(rundir):
    """The time limit of a job also ends VASP"""
    reference()
    code = "import os,time; open('pid','w').write(str(os.getpid())); time.sleep(60)"
    p = subprocess.Popen(
        [sys.executable, unchanged.__file__, "--interval", "0.05", ".", sys.executable, "-c", code]
    )
    while not (rundir / "pid").exists() or not (rundir / "pid").read_text():
        time.sleep(0.05)
    p.terminate()
    assert p.wait(timeout=10) == 128 + signal.SIGTERM
    with pytest.raises(ProcessLookupError):
        os.kill(int((rundir / "pid").read_text()), 0)


def test_loop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_baseinput(INCAR)
    params = make_params(
        reject_unchanged={"enabled": True, "moment_tol": 0.2}, log={"trials": True}
    )

    def ref():
        with open("0/output/REFERENCE_STATE.json") as f:
            return json.load(f)["state"]["moments"]

    abics(params)
    assert not os.path.exists("0/output/REFERENCE_STATE.json")  # step 0
    out = "0/output"
    watch([B, A], -50.0, cwd=out)
    abics(params)
    assert ref() == A
    # unchanged: rejected although the unrelaxed energy is lower
    assert watch([NEAR_A] * 8, -60.0, cwd=out)[1] < 8
    abics(params)
    assert not os.path.exists("0/output/UNCHANGED.json")
    assert ref() == A
    # changed and lower: accepted, and the new state is the reference
    assert watch([B] * 3, -51.0, cwd=out)[1] == 3
    abics(params)
    assert ref() == B
    # changed and much higher: rejected in the usual way
    assert watch([A] * 3, 1000.0, cwd=out)[1] == 3
    abics(params)
    assert ref() == B
    assert watch([B] * 8, -60.0, cwd=out)[1] < 8
    # switched off in the meantime: the unfinished run must still not be accepted
    del params["sampling"]["spinQA"]["reject_unchanged"]
    abics(params)
    assert not os.path.exists("0/output/REFERENCE_STATE.json")

    current = [float(l.split()[-1]) for l in open("0/obs.dat") if l[0] != "#"]
    assert current == pytest.approx([-50, -50, -51, -51, -51])
    rows = list(csv.DictReader(open("0/trials.csv")))
    assert [r["accepted"] for r in rows] == ["", "0", "1", "0", "0"]
    assert [r["early_rejected"] for r in rows] == ["", "1", "0", "0", "1"]
    assert float(rows[1]["energy_trial"]) == -60.0


def test_same_random_numbers(tmp_path, monkeypatch):
    """An early rejection uses the random numbers of a normal one"""
    state = {}
    for name in ("early", "normal"):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        make_baseinput(INCAR)
        params = make_params(reject_unchanged={"enabled": True})
        abics(params)
        watch([A], -50.0, cwd="0/output")
        abics(params)
        watch([NEAR_A] * 6 if name == "early" else [B], 1000.0, cwd="0/output")
        assert (unchanged.read_unchanged("0/output") is not None) == (name == "early")
        abics(params)
        with open("0/output/POSCAR", "rb") as f, open("0/rand_state.pickle", "rb") as g:
            state[name] = f.read(), g.read()
    assert state["early"] == state["normal"]


@pytest.mark.parametrize(
    "d",
    [
        True,
        {"enabled": 1},
        {"enabled": True, "tol": 0.1},
        {"moment_tol": 0},
        {"occupation_tol": "0.1"},
        {"min_ionic_steps": 0},
        {"min_ionic_steps": 1.5},
    ],
)
def test_params_errors(d):
    with pytest.raises(InputError):
        SpinQAParams.from_dict({"reject_unchanged": d})


def test_params(tmp_path, monkeypatch):
    assert SpinQAParams.from_dict({}).reject_unchanged is None
    assert SpinQAParams.from_dict({"reject_unchanged": {"moment_tol": 0.1}}).reject_unchanged is None
    p = SpinQAParams.from_dict({"reject_unchanged": {"enabled": True, "moment_tol": 0.1}})
    assert p.reject_unchanged == {"moment_tol": 0.1, "occupation_tol": 0.3, "min_ionic_steps": 1}
    with pytest.raises(InputError, match="spinflip"):
        SpinQAParams.from_dict(
            {"reject_unchanged": {"enabled": True}, "trial_weights": {"spinflip": 1.0}}
        )
    monkeypatch.chdir(tmp_path)
    make_baseinput("ISPIN = 2\n")
    with pytest.raises(InputError, match="LORBIT"):
        main_spinqa(make_params(reject_unchanged={"enabled": True}))

