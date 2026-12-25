# ab-Initio Configuration Sampling tool kit (abICS)
# Tests of the charge/spin lattice model (abics.applications.charge_spin_lattice)
#   pytest -q tests/test_charge_spin.py
import itertools
import json

import numpy as np
import numpy.random as rand
import pytest
import toml

from abics.applications.charge_spin_lattice.model_setup import ChargeSpinLattice
from abics.applications.charge_spin_lattice.pair_model import PairModel
from abics.applications.charge_spin_lattice.params import ChargeSpinParams
from abics.applications.latgas_abinitio_interface.defect import DFTConfigParams, defect_config
from abics.exception import InputError
from abics.sampling.mc import CanonicalMonteCarlo

# two "Mn" sites and two "Ni" sites on a line in a 12 x 20 x 20 cell: neighbours 3 apart (shell 0), 6 apart (shell 1)
STATES = {"M4u": (4, "M4d"), "M4d": (4, "M4u"), "M3u": (3, "M3d"), "M3d": (3, "M3u"), "M3n": (3, "M3n"),
          "N2u": (2, "N2d"), "N2d": (2, "N2u"), "N3n": (3, "N3n")}
MN = ["M4u", "M4d", "M3u", "M3d", "M3n"]
NI = ["N2u", "N2d", "N3n"]


def model_dict(seed=1):
    r = np.random.RandomState(seed)
    names = sorted(STATES)
    pair = [[k, a, b, float(r.normal(0, 0.05))] for k in range(2) for a, b in itertools.combinations_with_replacement(names, 2)]
    pair = [p for p in pair if not (p[0] == 1 and p[1] == "M3n" and p[2] == "N3n")]        # one unseen pair
    return {"e0": -3.0, "states": {n: {"charge": q, "flip": f} for n, (q, f) in STATES.items()},
            "shells": [{"distance": 3.0, "tolerance": 0.05}, {"distance": 6.0, "tolerance": 0.05}],
            "site": {n: float(r.normal(0, 0.05)) for n in names}, "pair": pair}


def make_config(init=("M4u", "M4d", "N2u", "N2d")):
    num = {n: 0 for n in MN + NI}
    for n in init:
        num[n] += 1
    grp = lambda names, el: "".join('[[config.defect_structure.groups]]\nname = "%s"\nspecies = ["%s"]\nnum = %d\n' % (n, el, num[n]) for n in names)
    t = """
[config]
unitcell = [[12.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]
supercell = [1, 1, 1]
[[config.base_structure]]
type = "O"
coords = [[0.5, 0.5, 0.5]]
[[config.defect_structure]]
coords = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
""" + grp(MN, "Mn") + """
[[config.defect_structure]]
coords = [[0.25, 0.0, 0.0], [0.75, 0.0, 0.0]]
""" + grp(NI, "Ni")
    return defect_config(DFTConfigParams.from_dict(toml.loads(t)["config"]))


def make_model(weights=None, charge_sum_allowed=None, init=("M4u", "M4d", "N2u", "N2d")):
    d = {"model_file": "unused"}
    if weights is not None:
        d["weights"] = weights
    if charge_sum_allowed is not None:
        d["charge_sum_allowed"] = charge_sum_allowed
    model = ChargeSpinLattice(PairModel(model_dict()), ChargeSpinParams.from_dict(d))
    config = make_config(init)
    model.set_states(config, list(init))
    return model, config


def brute_energy(md, names, coords=(0.0, 6.0, 3.0, 9.0), cell=12.0):
    """Independent evaluation: sites in the order Mn1, Mn2, Ni1, Ni2 at x = 0, 6, 3, 9."""
    J = {(k, a, b): j for k, a, b, j in md["pair"]}
    e = md["e0"] + sum(md["site"][n] for n in names)
    for i in range(4):
        for j in range(i + 1, 4):
            d = abs(coords[i] - coords[j]); d = min(d, cell - d)
            for k, sh in enumerate(md["shells"]):
                if abs(d - sh["distance"]) <= sh["tolerance"]:
                    a, b = sorted((names[i], names[j]))
                    e += J.get((k, a, b), 0.0)
    return e


def all_configs():
    return [m + n for m in itertools.product(MN, repeat=2) for n in itertools.product(NI, repeat=2)]


def test_energy_matches_independent_sum():
    model, config = make_model()
    md = model_dict()
    for names in all_configs()[::7]:
        model.set_states(config, list(names))
        assert model.energy(config) == pytest.approx(brute_energy(md, names), abs=1e-12)


def test_pairs_counted_once_per_shell():
    model, config = make_model()
    model.states(config)
    # ring of 4 sites, spacing 3: four pairs at 3 A, two pairs at 6 A
    assert [len(i) for i, _ in model.pm.pairs] == [4, 2]


def test_unseen_pairs_and_charge_sum():
    model, config = make_model(init=("M3n", "M4u", "N3n", "N2u"))
    s = model.states(config)
    assert model.pm.charge_sum(s) == 3 + 4 + 3 + 2
    model.set_states(config, ["M3n", "M4u", "N2u", "N2d"])
    assert model.pm.n_unseen(model.states(config)) == 0
    # M3n (x=0) and N3n: 3 apart for both Ni sites -> shell 0, which has a parameter; shell 1 (M-M, N-N) cannot hold this pair
    model.set_states(config, ["M3n", "M4u", "N3n", "N3n"])
    assert model.pm.n_unseen(model.states(config)) == 0


def run_mc(model, config, kT, nsteps, seed):
    rand.seed(seed)
    mc = CanonicalMonteCarlo(model, kT, config)
    mc.energy = model.energy(config)
    count = {}
    for n in range(nsteps):
        mc.MCstep()
        k = tuple(n for row in model.state_names(mc.config) for n in row)
        count[k] = count.get(k, 0) + 1
        if n % 500 == 0:        # the running energy stays equal to the energy of the configuration
            assert mc.energy == pytest.approx(model.pm.energy(model.states(mc.config)), abs=1e-9)
    return count, mc


def boltzmann(md, kT, allowed):
    cs = [c for c in all_configs() if allowed(c)]
    w = np.array([np.exp(-brute_energy(md, c) / kT) for c in cs])
    return dict(zip(cs, w / w.sum()))


@pytest.mark.parametrize("weights,window", [
    ({"flip": 1, "change": 1, "exchange": 1, "transfer": 1}, None),
    ({"flip": 1, "change": 1, "exchange": 1, "transfer": 1}, [12, 13]),
    ({"flip": 0, "change": 1, "exchange": 0, "transfer": 0}, [12, 13]),
    ({"flip": 1, "change": 0, "exchange": 1, "transfer": 1}, [12]),
])
def test_sampling_reproduces_boltzmann(weights, window):
    """Exact check of detailed balance, including the transfer correction and rejection on constraint violation."""
    kT = 0.1
    md = model_dict()
    model, config = make_model(weights, window)
    q = lambda c: sum(STATES[n][0] for n in c)
    allowed = (lambda c: True) if window is None else (lambda c: q(c) in window)
    exact = boltzmann(md, kT, allowed)
    if weights["change"] == 0:
        # without 'change' the walk is limited to what flip / exchange / transfer reach from the start: all of charge 12
        assert window == [12]
    nsteps = 200000
    count, mc = run_mc(model, config, kT, nsteps, seed=7)
    assert set(count) <= set(exact)
    assert all(c in count for c, w in exact.items() if w > 1e-4)    # every allowed configuration of some weight is visited
    p = np.array([count.get(c, 0) / nsteps for c in exact])
    e = np.array(list(exact.values()))
    # statistical noise at this length gives 0.03-0.05; a transfer step without its dW correction gives 0.12 (window [12])
    assert np.abs(p - e).sum() < 0.07
    big = e > 0.01
    assert np.all(np.abs(p[big] / e[big] - 1) < 0.2)                 # noise 0.08-0.11; without dW 0.34


def test_constraint_violation_is_rejected_not_redrawn():
    model, config = make_model({"flip": 0, "change": 1, "exchange": 0, "transfer": 0}, [12])
    count, mc = run_mc(model, config, 0.05, 20000, seed=3)
    assert all(sum(STATES[n][0] for n in c) == 12 for c in count)
    st = model.stat["change"]
    assert st["proposed"] == 20000 and st["constraint"] > 0
    assert mc.nfail == st["constraint"] + st["null"]
    assert mc.naccepted == st["accepted"]


def test_state_constraint_function():
    model, config = make_model()
    model.params.state_constraint = lambda names: names[0][0] != "M3n"       # first Mn site may not be M3n
    count, _ = run_mc(model, config, 0.05, 20000, seed=5)
    assert all(c[0] != "M3n" for c in count)
    assert any(c[1] == "M3n" for c in count)


def test_input_errors():
    with pytest.raises(InputError):
        ChargeSpinParams.from_dict({"model_file": "x", "weights": {"swap": 1}})
    with pytest.raises(InputError):
        ChargeSpinParams.from_dict({"model_file": "x", "weights": {m: 0 for m in ("flip", "change", "exchange", "transfer")}})
    with pytest.raises(InputError):
        ChargeSpinParams.from_dict({"weights": {}})
    with pytest.raises(InputError):
        ChargeSpinParams.from_dict({"model_file": "x", "charge_sum_allowed": 144})
    model, config = make_model()
    with pytest.raises(InputError):
        model.set_states(config, ["N2u", "M4d", "N2u", "N2d"])              # Ni state on a Mn site
    bad = model_dict(); bad["states"]["M4u"]["flip"] = "M3u"
    with pytest.raises(InputError):
        PairModel(bad)


def test_minimum_image_in_a_non_orthogonal_cell():
    """4 x 4 triangular lattice (a = 1) in a 120-degree cell: 6 first, 6 second and 3 distinct third neighbours per site."""
    md = model_dict()
    md["shells"] = [{"distance": d, "tolerance": 0.01} for d in (1.0, 3 ** 0.5, 2.0)]
    md["pair"] = []
    pm = PairModel(md)
    lattice = np.array([[4.0, 0.0, 0.0], [-2.0, 2.0 * 3 ** 0.5, 0.0], [0.0, 0.0, 30.0]])
    frac = np.array([[i / 4 + 1e-12 * (i - j), j / 4 - 1e-12 * i, 0.0] for i in range(4) for j in range(4)])
    pm.set_geometry(lattice, frac)
    assert [len(i) for i, _ in pm.pairs] == [16 * 6 // 2, 16 * 6 // 2, 16 * 3 // 2]


def test_max_unseen_pairs():
    """The model of the tests lacks the pair (M3n, N3n) at 6 A, which no geometry here can form; remove one that can."""
    md = model_dict()
    md["pair"] = [p for p in md["pair"] if not (p[0] == 0 and p[1] == "M3n" and p[2] == "N3n")]
    params = ChargeSpinParams.from_dict({"model_file": "unused", "max_unseen_pairs": 0})
    model = ChargeSpinLattice(PairModel(md), params)
    config = make_config()
    model.set_states(config, ["M4u", "M4d", "N2u", "N2d"])
    count, _ = run_mc(model, config, 0.1, 20000, seed=2)
    assert not any("M3n" in c[:2] and "N3n" in c[2:] for c in count)       # every Mn-Ni pair is 3 A apart here
    assert any("M3n" in c[:2] for c in count) and any("N3n" in c[2:] for c in count)
    assert model.stat["change"]["constraint"] > 0
    with pytest.raises(InputError):
        ChargeSpinParams.from_dict({"model_file": "x", "max_unseen_pairs": -1})
