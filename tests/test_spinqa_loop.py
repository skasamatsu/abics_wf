"""
Tests of the LPR run loop (abics_spinqa called in turn with VASP) with a mock in
place of VASP: a cheap, deterministic function of the input files.
"""

import csv
import gzip
import os

import numpy as np
import pytest
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Incar

from abics.applications.latgas_abinitio_interface.vasp import read_run_status
from abics.applications.spin_quasi_anneal.params import SpinQAParams
from abics.exception import InputError
from abics.scripts.main_spinqa import main_spinqa

L = 4.17
FCC = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]


def make_params(**spinqa):
    base = [
        {"type": "Ni", "coords": "\n".join("%f %f %f" % c for c in FCC)},
        {"type": "O", "coords": "\n".join("%f %f %f" % (c[0] + 0.5, c[1], c[2]) for c in FCC)},
    ]
    return {
        "sampling": {
            "nreplicas": 1,
            "nprocs_per_replica": 1,
            "kTstart": 3000.0,
            "kTend": 3000.0,
            "nsteps": 100,
            "RXtrial_frequency": 1,
            "sample_frequency": 1,
            "print_frequency": 1,
            "seed": 12345,
            "spinQA": {"perturb_distance": 0.4, "perturb_species": ["Ni"], **spinqa},
            "solver": {
                "type": "vasp",
                "path": "vasp",
                "base_input_dir": "./baseinput",
                "perturb": 0.0,
                "run_scheme": "mpi_spawn_ready",
            },
        },
        "config": {
            "unitcell": [[L, 0, 0], [0, L, 0], [0, 0, L]],
            "supercell": [1, 1, 1],
            "base_structure": base,
        },
    }


def make_baseinput(incar="ISTART = 1\nNELM = 5\n"):
    os.mkdir("baseinput")
    with open("baseinput/INCAR", "w") as f:
        f.write(incar)
    with open("baseinput/KPOINTS", "w") as f:
        f.write("Gamma\n0\nGamma\n1 1 1\n0 0 0\n")
    with open("baseinput/POSCAR", "w") as f:
        f.write(Structure([[L, 0, 0], [0, L, 0], [0, 0, L]], ["Ni"], [[0, 0, 0]]).to(fmt="poscar"))


def outcar(errors=(0.0, 0.0), drift=True, end="converged", nelect=100.0):
    text = "   NELM   =      5;   NELMIN=  2; NELMDL= -5     # of ELM steps\n"
    text += "   NELECT =     %.4f    total number of electrons\n" % nelect
    for i, e in enumerate(errors):
        text += "----- Iteration      1(%4d)  -----\n" % (i + 1)
        value = "%.7f" % (nelect + e) if e is not None else "**********"
        # the line can appear more than once in an SCF step
        text += (" number of electron     %s magnetization      1.0\n" % value) * 2
    if drift:
        text += "    total drift:       0.0   0.0   0.0\n"
    if end == "converged":
        text += " reached required accuracy - stopping structural energy minimisation\n"
    if end != "crashed":
        text += " General timing and accounting informations for this job:\n"
    return text


def mock_vasp(workdir):
    st = Structure.from_file(os.path.join(workdir, "POSCAR"))
    wave = b"none"
    if os.path.exists(os.path.join(workdir, "WAVECAR")):
        with open(os.path.join(workdir, "WAVECAR"), "rb") as f:
            wave = f.read()
    x = st.cart_coords
    energy = -50.0 + 0.3 * (np.sin(4.0 * np.pi / L * x) ** 2).sum() + 1e-3 * len(wave)
    st = Structure(st.lattice, st.species, x + 0.02 * np.sin(5.0 * x), coords_are_cartesian=True)
    st.to(fmt="poscar", filename=os.path.join(workdir, "CONTCAR"))
    with open(os.path.join(workdir, "WAVECAR"), "wb") as f:
        f.write(wave[-6:] + b"%d" % (abs(energy) * 1000))
    with open(os.path.join(workdir, "OUTCAR"), "w") as f:
        f.write(outcar())
    oszicar = os.path.join(workdir, "OSZICAR")
    with open(oszicar, "w") as f:
        f.write("       N       E    dE    d eps   ncg   rms\n")
        f.write("DAV:   1    -0.1E+02   -0.1E+02   -0.1E+02   100   0.1E+01\n")
        f.write("DAV:   2    -0.1E+02   -0.1E-05   -0.1E-05   100   0.1E-02\n")
        f.write("   1 F= %.8E E0= %.8E  d E =0.0  mag=     1.0000\n" % (energy, energy))
    # abICS waits until OSZICAR is newer than INCAR
    t = os.stat(os.path.join(workdir, "INCAR")).st_mtime + 1
    os.utime(oszicar, (t, t))
    return energy


def abics(params):
    cwd = os.getcwd()
    try:
        with pytest.raises(SystemExit) as e:  # each call ends after preparing an input
            main_spinqa(params)
        assert e.value.code == 0
    finally:
        os.chdir(cwd)


def run_loop(params, nsteps):
    abics(params)
    energies = []
    for _ in range(nsteps):
        energies.append(mock_vasp("0/output"))
        abics(params)
    return energies


def read(fname):
    with open(fname, "rb") as f:
        return f.read()


def test_link_wavecar(tmp_path, monkeypatch):
    """WAVECAR.N of an unchanged state is a link, and nothing else changes"""
    nsteps = 12
    for name, log in (("copy", {}), ("link", {"link_wavecar": True})):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        make_baseinput()
        run_loop(make_params(log=log), nsteps)
    os.chdir(tmp_path)
    energy = [float(l.split()[-1]) for l in open("link/0/obs.dat") if l[0] != "#"]
    links = 0
    for n in range(nsteps):
        f = f"link/0/WAVECAR.{n}"
        assert read(f) == read(f"copy/0/WAVECAR.{n}")
        assert not os.path.islink(f"copy/0/WAVECAR.{n}")
        if n == 0 or energy[n] != energy[n - 1]:  # initial or accepted
            assert not os.path.islink(f)
        else:
            links += 1
            target = os.readlink(f)
            assert "/" not in target and not os.path.islink(f"link/0/{target}")
    assert 0 < links < nsteps - 1
    for f in ("obs.dat", "rand_state.pickle", "output/POSCAR", "output/WAVECAR"):
        assert read(f"link/0/{f}") == read(f"copy/0/{f}")
    # a link left for the next step (interrupted run) is replaced, not written through
    os.chdir("link")
    before = read("0/WAVECAR.0")
    for n in range(nsteps, nsteps + 30):
        os.symlink("WAVECAR.0", f"0/WAVECAR.{n}")
    while True:
        e = mock_vasp("0/output")
        abics(make_params(log={"link_wavecar": True}))
        n = sum(1 for l in open("0/obs.dat") if l[0] != "#") - 1
        acc = [float(l.split()[-1]) for l in open("0/obs.dat") if l[0] != "#"]
        if acc[-1] != acc[-2]:
            break
    assert read("0/WAVECAR.0") == before
    assert not os.path.islink(f"0/WAVECAR.{n}")
    with pytest.raises(InputError):
        SpinQAParams.from_dict({"log": {"link_wavecar": 1}})


def test_log(tmp_path, monkeypatch):
    """The log is complete, and switching it on does not change the calculation"""
    nsteps = 8
    energies = {}
    log = {"trials": True, "keep_outputs": ["OUTCAR", "OSZICAR"]}
    for name, spinqa in (("off", {}), ("on", {"log": log})):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        make_baseinput()
        energies[name] = run_loop(make_params(**spinqa), nsteps)
    assert energies["on"] == energies["off"]

    files = {}
    for name in ("off", "on"):
        files[name] = sorted(
            os.path.relpath(os.path.join(d, f), tmp_path / name)
            for d, _, fs in os.walk(tmp_path / name)
            for f in fs
        )
    extra = ["0/trials.csv"]
    extra += [f"0/trials/{f}.{i}.gz" for f in ("OSZICAR", "OUTCAR") for i in range(nsteps)]
    assert sorted(files["off"] + extra) == files["on"]
    for f in files["off"]:
        assert read(tmp_path / "off" / f) == read(tmp_path / "on" / f), f

    monkeypatch.chdir(tmp_path / "on" / "0")
    with open("trials.csv") as f:
        rows = list(csv.DictReader(f))
    current = [float(l.split()[-1]) for l in open("obs.dat") if l[0] != "#"]
    assert [int(r["step"]) for r in rows] == list(range(nsteps))
    assert rows[0]["trial_type"] == "initial"
    assert rows[0]["accepted"] == ""
    accepted = [r["accepted"] for r in rows[1:]]
    assert set(accepted) == {"0", "1"}  # the test has to cover both
    for i, r in enumerate(rows):
        assert float(r["energy_trial"]) == pytest.approx(energies["on"][i], abs=1e-6)
        assert r["run_status"] == "ionic_converged"
        assert (r["ionic_steps"], r["scf_steps"], r["nelm_hits"]) == ("1", "2", "0")
        if i:
            assert r["trial_type"] in ("perturb", "moveinout")
            assert r["species"] == "Ni" and 1 <= int(r["atom"]) <= 4
            assert float(r["energy_before"]) == pytest.approx(current[i - 1])
            expected = r["energy_trial"] if r["accepted"] == "1" else r["energy_before"]
            assert current[i] == pytest.approx(float(expected))
    # the logged atom is the one that was moved
    for i, r in enumerate(rows):
        if r["trial_type"] == "perturb" and r["accepted"] == "1":
            old = Structure.from_file(f"structure.{i - 1}.vasp")
            new = Structure.from_file(f"structure_norel.{i}.vasp")
            moved = [k + 1 for k in range(8) if old[k].distance(new[k]) > 0.1]
            assert moved == [int(r["atom"])]
    with gzip.open("trials/OUTCAR.3.gz", "rt") as f:
        assert f.read() == outcar()


def test_log_failure_is_harmless(tmp_path, monkeypatch):
    """An unreadable solver output must not stop the loop because of the log"""
    monkeypatch.chdir(tmp_path)
    make_baseinput()
    params = make_params(log={"trials": True, "keep_outputs": ["OUTCAR"]})
    abics(params)
    for _ in range(3):
        mock_vasp("0/output")
        os.remove("0/output/OUTCAR")
        abics(params)
    with open("0/trials.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["run_status"] for r in rows] == ["", "", ""]


OSZICAR_LINES = "DAV:   1  -1.0\n" * 5 + "   1 F= -1. E0= -1.\n" + "CGA:   1  -1.0\n" * 3


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, ("ionic_converged", 0.0, 0, False)),
        ({"end": "ended"}, ("ended", 0.0, 0, False)),
        ({"end": "crashed", "drift": False}, ("incomplete", 0.0, 0, False)),
        ({"errors": (0.0, 0.01, 0.0)}, ("ionic_converged", 0.01, 1, False)),
        ({"errors": (-0.02, 0.0, 0.01)}, ("ionic_converged", 0.02, 2, True)),
        ({"errors": (0.0, 1e-4)}, ("ionic_converged", 1e-4, 0, False)),
        ({"errors": (0.0, None, 0.0)}, ("ionic_converged", float("inf"), 1, False)),
        ({"errors": ()}, ("ionic_converged", None, 0, False)),
    ],
)
def test_read_run_status(tmp_path, kwargs, expected):
    (tmp_path / "OUTCAR").write_text(outcar(**kwargs))
    (tmp_path / "OSZICAR").write_text(OSZICAR_LINES)
    s = read_run_status(str(tmp_path))
    status, error, bad_steps, last_bad = expected
    assert s["run_status"] == status
    assert s["max_electron_error"] == (None if error is None else pytest.approx(error, abs=1e-6))
    assert (s["bad_scf_steps"], s["last_scf_bad"]) == (bad_steps, last_bad)
    assert (s["ionic_steps"], s["scf_steps"], s["nelm_hits"]) == (1, 8, 1)


def make_init_dir(shift=0.05, species=("Ni", "O"), cell=L, wavecar=b"init-wave", incar="ISTART = 0\n"):
    os.mkdir("init")
    frac = np.array(FCC + [(c[0] + 0.5, c[1], c[2]) for c in FCC])
    st = Structure(np.eye(3) * cell, [species[0]] * 4 + [species[1]] * 4, frac)
    st = Structure(st.lattice, st.species, st.cart_coords + shift, coords_are_cartesian=True)
    st.to(fmt="poscar", filename="init/CONTCAR")
    with open("init/WAVECAR", "wb") as f:
        f.write(wavecar)
    with open("init/INCAR", "w") as f:
        f.write(incar)
    return st


def test_init_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_baseinput()
    init = make_init_dir()
    params = make_params(init_dir="init", log={"trials": True})
    abics(params)
    # step 0 is calculated from the given positions and wave function
    assert read("0/output/WAVECAR") == b"init-wave"
    written = Structure.from_file("0/output/POSCAR")
    assert np.allclose(written.cart_coords, init.cart_coords, atol=1e-8)
    energy = mock_vasp("0/output")
    after_step0 = read("0/output/WAVECAR")
    abics(params)
    start = Structure.from_file("0/structure_norel.0.vasp")
    assert np.allclose(start.cart_coords, init.cart_coords, atol=1e-8)
    assert float(open("0/obs.dat").readlines()[-1].split()[-1]) == pytest.approx(energy)
    # the first trial starts from the result of step 0, not from init_dir again
    assert read("0/output/WAVECAR") == after_step0
    # once the run has started, init_dir is not needed any more
    os.remove("init/CONTCAR")
    os.remove("init/WAVECAR")
    for _ in range(3):
        mock_vasp("0/output")
        abics(params)
    assert len(open("0/trials.csv").readlines()) == 5


def test_init_dir_same_as_copying(tmp_path, monkeypatch):
    """init_dir does the same as copying the files by hand before step 0"""
    result = {}
    for name in ("copy", "init_dir"):
        (tmp_path / name).mkdir()
        monkeypatch.chdir(tmp_path / name)
        make_baseinput()
        make_init_dir()
        if name == "init_dir":
            params = make_params(init_dir="init")
            energies = run_loop(params, 6)
        else:
            params = make_params()
            abics(params)
            with open("0/output/POSCAR", "wb") as f:
                f.write(read("init/CONTCAR"))
            with open("0/output/WAVECAR", "wb") as f:
                f.write(read("init/WAVECAR"))
            energies = []
            for _ in range(6):
                energies.append(mock_vasp("0/output"))
                abics(params)
        poscar = Structure.from_file("0/output/POSCAR").cart_coords
        result[name] = energies, poscar, read("0/rand_state.pickle")
    a, b = result["copy"], result["init_dir"]
    assert a[0] == pytest.approx(b[0], abs=1e-9)
    assert np.allclose(a[1], b[1], atol=1e-8)
    assert a[2] == b[2]


@pytest.mark.parametrize(
    "init, incar, message",
    [
        ({"wavecar": b""}, None, "WAVECAR is missing or empty"),
        ({"species": ("Ni", "S")}, None, "composition"),
        ({"cell": L + 0.1}, None, "cell"),
        (None, None, "CONTCAR is missing or empty"),
    ],
)
def test_init_dir_errors(tmp_path, monkeypatch, init, incar, message):
    monkeypatch.chdir(tmp_path)
    make_baseinput(incar or "ISTART = 1\n")
    if init is not None:
        make_init_dir(**init)
    with pytest.raises(InputError, match=message):
        main_spinqa(make_params(init_dir="init"))
    assert not os.path.exists("0")  # nothing has been written


@pytest.mark.parametrize(
    "incar, first, later, warns",
    [
        ("NELM = 5\n", None, 1, False),
        ("ISTART = 0\n", 0, 1, True),
        ("ISTART = 1\n", 1, 1, False),
        ("ISTART = 2\n", 2, 2, False),
    ],
)
def test_istart(tmp_path, monkeypatch, caplog, incar, first, later, warns):
    """ISTART makes VASP read the WAVECAR whenever abICS writes one"""
    monkeypatch.chdir(tmp_path)
    make_baseinput(incar)
    caplog.set_level("WARNING", logger="main")

    def istart():
        return Incar.from_file("0/output/INCAR").get("ISTART")

    params = make_params()
    abics(params)  # step 0 has no wave function
    assert not os.path.exists("0/output/WAVECAR")
    assert istart() == first
    assert "ISTART" not in caplog.text
    for _ in range(3):
        mock_vasp("0/output")
        abics(params)
        assert istart() == later
    assert ("ISTART" in caplog.text) == warns


def test_istart_init_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_baseinput("ISTART = 0\n")
    make_init_dir()
    abics(make_params(init_dir="init"))
    assert Incar.from_file("0/output/INCAR")["ISTART"] == 1
    assert read("0/output/WAVECAR") == b"init-wave"


def test_init_dir_warnings(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    make_baseinput("ISTART = 1\nMAGMOM = 4*1.0 4*0.0\n")
    make_init_dir(shift=1.0, incar="MAGMOM = 2*1.0 2*-1.0 4*0.0\n")
    caplog.set_level("WARNING", logger="main")
    abics(make_params(init_dir="init"))
    assert "MAGMOM" in caplog.text
    assert "same order" in caplog.text
