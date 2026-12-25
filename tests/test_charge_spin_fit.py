# ab-Initio Configuration Sampling tool kit (abICS)
# Tests of labels, geometry, fit and site rule of the charge/spin lattice model
#   pytest -q tests/test_charge_spin_fit.py
# The tests marked "data" compare with results on the NMC data they were developed on; they run only when
# CHARGE_SPIN_DATA names a directory with labels.csv, pair_model.json, pair_model_check.csv, POSCAR and,
# optionally, outcar/{OUTCAR,target.states}.
import csv
import itertools
import json
import os

import numpy as np
import pytest

from abics.applications.charge_spin_lattice import labels as lb
from abics.applications.charge_spin_lattice.fit import cross_validate, fit_pair_model
from abics.applications.charge_spin_lattice.geometry import find_shells, min_image_distances
from abics.applications.charge_spin_lattice.pair_model import PairModel
from abics.applications.charge_spin_lattice.rule import SiteRule, occurrence_rule
from abics.exception import InputError

DATA = os.environ.get("CHARGE_SPIN_DATA")
data = pytest.mark.skipif(not DATA, reason="CHARGE_SPIN_DATA not set")


def test_labels():
    assert lb.parse_label("Ni+2.2u") == ("Ni", 2, 2, "u")
    assert lb.parse_label("V+3.2d") == ("V", 3, 2, "d")
    assert lb.flip_label("Mn+3.4d") == "Mn+3.4u" and lb.flip_label("Co+3.0n") == "Co+3.0n"
    assert lb.state_key("Ni+3.1d") == "Ni+3.1" and lb.label_charge("Co+4.1u") == 4
    assert lb.signed_two_s("Mn+4.3d") == -3 and lb.signed_two_s("Co+3.0n") == 0
    assert lb.make_label("Mn", 4, 3, up=False) == "Mn+4.3d" and lb.make_label("Co", 3, 0) == "Co+3.0n"
    with pytest.raises(InputError):
        lb.parse_label("Ni2+")


def test_classify_site():
    r = np.linalg.qr(np.random.RandomState(0).normal(size=(5, 5)))[0]
    occ = lambda v: r @ np.diag(v) @ r.T                       # occupation matrix with eigenvalues v
    # Ni2+: 5 up, 3 down; partial occupations below the threshold do not count
    m = [occ([0.97, 0.98, 0.96, 0.99, 0.95]), occ([0.96, 0.97, 0.98, 0.45, 0.40])]
    assert lb.classify_site("Ni", m, 1.7, 0.90) == "Ni+2.2u"
    assert lb.classify_site("Ni", m, -1.7, 0.90) == "Ni+2.2d"
    # the threshold decides: low-spin Mn3+ (minority eigenvalue 0.86) against Mn4+
    m = [occ([0.95, 0.96, 0.97, 0.3, 0.3]), occ([0.86, 0.2, 0.2, 0.1, 0.1])]
    assert lb.classify_site("Mn", m, 2.0, 0.70) == "Mn+3.2u"
    assert lb.classify_site("Mn", m, 2.0, 0.90) == "Mn+4.3u"
    assert lb.classify_site("Co", [occ([0.97] * 3 + [0.4, 0.4])] * 2, 0.0, 0.80) == "Co+3.0n"


def test_read_outcar(tmp_path):
    def block(atom, up, dn):
        rows = lambda v: "\n".join(" ".join("%8.4f" % (v[i] if i == j else 0.0) for j in range(5)) for i in range(5))
        return "atom = %3d  type =  1  l = 2\n\n onsite density matrix\n\nspin component  1\n\n%s\n\nspin component  2\n\n%s\n\n occupancies and eigenvectors\n" % (
            atom, rows(up), rows(dn))
    mag = lambda v: " magnetization (x)\n\n# of ion       s       p       d       tot\n------------------------------------------\n" + "".join(
        "%5d   0.0   0.0   %6.3f   %6.3f\n" % (i + 1, x, x) for i, x in enumerate(v)) + "--------------------------------------------------\n"
    full, t2g = [0.97] * 5, [0.96, 0.97, 0.98, 0.4, 0.4]
    text = block(1, t2g, t2g) + block(2, full, t2g) + mag([0.3, 0.9]) + "later step\n" + block(1, t2g, t2g) + block(2, t2g, full) + mag([0.0, -1.7])
    f = tmp_path / "OUTCAR"
    f.write_text(text)
    mats, mom = lb.read_outcar(str(f))
    assert sorted(mats) == [1, 2] and mom == {1: 0.0, 2: -1.7}                 # the last blocks win
    assert lb.labels_from_outcar(str(f), {1: "Co", 2: "Ni"}, {"Co": 0.8, "Ni": 0.9}) == {1: "Co+3.0n", 2: "Ni+2.2d"}
    with pytest.raises(InputError):
        lb.labels_from_outcar(str(f), {3: "Ni"}, {"Ni": 0.9})


def triangular(n=4, a=2.87, c=14.0):
    """n x n triangular layer in a hexagonal cell (120 degrees), as the metal layer of a layered oxide."""
    lat = np.array([[n * a, 0, 0], [-n * a / 2, n * a * np.sqrt(3) / 2, 0], [0, 0, c]])
    frac = np.array([[i / n, j / n, 0.0] for i in range(n) for j in range(n)])
    return lat, frac


def test_min_image_hexagonal():
    lat, frac = triangular()
    d = min_image_distances(lat, frac)
    assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0)
    # every site of a triangular lattice has 6 first, 6 second and 6 third neighbours; rounding the fractional
    # difference alone (no image search) misses some in the 120 degree cell
    sh = find_shells(d, 6.0)
    assert [round(x, 2) for x, _ in sh] == [2.87, 4.97, 5.74]
    assert sh[0][1] == 16 * 6 // 2 and sh[1][1] == 16 * 6 // 2
    assert sh[2][1] == 16 * 6 // 2 // 2      # in a 4 x 4 cell a third neighbour is reached in two directions: 3 distinct


def random_model(states, nshell, seed):
    r = np.random.RandomState(seed)
    keys = sorted({lb.state_key(s) for s in states})
    eps = dict(zip(keys, r.normal(0, 0.3, len(keys))))
    J = {}
    for k in range(nshell):
        for a, b in itertools.combinations_with_replacement(sorted(states), 2):
            fa, fb = sorted((lb.flip_label(a), lb.flip_label(b)))
            J[(k, a, b)] = J.get((k, fa, fb), r.normal(0, 0.05))       # flip symmetric
    return {"e0": -10.0, "states": {s: {"charge": lb.label_charge(s), "flip": lb.flip_label(s)} for s in states},
            "shells": [{"distance": d, "tolerance": 0.02} for d in (2.87, 4.97)[:nshell]],
            "site": {s: float(eps[lb.state_key(s)]) for s in states}, "pair": [[k, a, b, float(v)] for (k, a, b), v in J.items()]}


def test_fit_recovers_model_and_is_flip_symmetric():
    lat, frac = triangular()
    states = ["Mn+4.3u", "Mn+4.3d", "Mn+3.4u", "Mn+3.4d", "Co+3.0n"]
    true = PairModel(random_model(states, 2, 3))
    true.set_geometry(lat, frac)
    r = np.random.RandomState(5)
    configs = [[states[i] for i in r.randint(0, len(states), 16)] for _ in range(400)]
    E = np.array([true.energy(np.array([true.index[x] for x in c])) for c in configs])
    shells = [(2.87, 0.02), (4.97, 0.02)]
    d = fit_pair_model(configs, E, lat, frac, shells, lam=1e-8)
    m = PairModel(d)
    m.set_geometry(lat, frac)
    en = lambda c: m.energy(np.array([m.index[x] for x in c]))
    test = [[states[i] for i in r.randint(0, len(states), 16)] for _ in range(50)]
    Et = np.array([true.energy(np.array([true.index[x] for x in c])) for c in test])
    assert np.abs(np.array([en(c) for c in test]) - Et).max() < 1e-5          # exact data, tiny ridge: the energies are recovered
    assert all(abs(en(c) - en([lb.flip_label(x) for x in c])) < 1e-10 for c in test)
    assert all(m.n_unseen(np.array([m.index[x] for x in c])) == 0 for c in test)
    # held-out predictions agree as well; weights are accepted
    cv = cross_validate(configs, E, lat, frac, shells, np.arange(400) % 5, lam=1e-8, weights=np.ones(400))
    assert np.abs(cv - E).max() < 1e-4


def test_fit_closes_states_under_flip():
    lat, frac = triangular()
    configs = [["Mn+4.3u"] * 16, ["Mn+4.3u"] * 15 + ["Mn+3.4u"]]
    d = fit_pair_model(configs, [0.0, 0.1], lat, frac, [(2.87, 0.02)])
    assert sorted(d["states"]) == ["Mn+3.4d", "Mn+3.4u", "Mn+4.3d", "Mn+4.3u"]
    m = PairModel(d)
    m.set_geometry(lat, frac)
    e = lambda c: m.energy(np.array([m.index[x] for x in c]))
    assert abs(e(["Mn+4.3d"] * 15 + ["Mn+3.4d"]) - e(configs[1])) < 1e-12


def test_occurrence_rule(tmp_path):
    nom = ["A+2.0n", "A+2.0n", "B+4.3u"]
    configs = [list(nom) for _ in range(90)]
    configs += [["A+3.1u", "A+2.0n", "B+4.3u"]] * 8 + [["A+2.0n", "A+3.1d", "B+4.3d"]] * 1 + [["A+2.0n", "A+2.0n", "B+3.4u"]] * 1
    rule = occurrence_rule(configs)                                 # 100 configurations: at least 2 needed
    assert rule.table == [{"A+2.0", "A+3.1"}, {"A+2.0"}, {"B+4.3"}]
    assert rule.sites_of("A+3.1") == [0]
    assert rule.allowed([["A+3.1d", "A+2.0n"], ["B+4.3d"]])         # spin direction does not matter; sublattices are concatenated
    assert not rule.allowed([["A+2.0n", "A+3.1u"], ["B+4.3u"]])
    assert occurrence_rule(configs, min_count=1, min_fraction=0.0).table[2] == {"B+4.3", "B+3.4"}
    assert occurrence_rule(configs, min_count=1, min_fraction=0.0, states={"A+3.1"}).table[2] == {"B+4.3"}
    f = tmp_path / "rule.json"
    rule.to_file(str(f))
    assert SiteRule.from_file(str(f)).table == rule.table
    with pytest.raises(InputError):
        rule.allowed([["A+2.0n"], ["B+4.3u"]])


# ---- regression on the NMC data -----------------------------------------------------------------------------------
def load_data():
    from pymatgen.core import Structure
    rows = list(csv.DictReader(open(os.path.join(DATA, "labels.csv"))))
    cols = [c for c in rows[0] if c[0] == "a" and c[1:].isdigit()]
    st = Structure.from_file(os.path.join(DATA, "POSCAR"))
    frac = st.frac_coords[[int(c[1:]) - 1 for c in cols]]
    return rows, cols, [[r[c] for c in cols] for r in rows], np.array([float(r["E0"]) for r in rows]), st.lattice.matrix, frac


SHELLS = [(2.87, 0.02), (4.96, 0.02), (5.03, 0.02), (5.73, 0.02), (5.79, 0.02)]


@data
def test_data_shells():
    _, _, _, _, lat, frac = load_data()
    d = min_image_distances(lat, frac)
    assert [int((np.abs(d[np.triu_indices(48, 1)] - x) <= t).sum()) for x, t in SHELLS] == [144, 144, 144, 72, 144]


@data
def test_data_fit_reproduces_exported_model():
    rows, cols, L, E, lat, frac = load_data()
    d = fit_pair_model(L, E, lat, frac, SHELLS, lam=0.1)
    ref = json.load(open(os.path.join(DATA, "pair_model.json")))
    assert sorted(d["states"]) == sorted(ref["states"]) and len(d["pair"]) == len(ref["pair"]) == 1115
    m = PairModel(d)
    m.set_geometry(lat, frac)
    chk = {(r["algo"], r["run"]): float(r["E_model"]) for r in csv.DictReader(open(os.path.join(DATA, "pair_model_check.csv")))}
    pred = np.array([m.energy(np.array([m.index[x] for x in c])) for c in L])
    assert np.abs(pred - np.array([chk[(r["algo"], r["run"])] for r in rows])).max() < 1e-6
    assert abs(np.sqrt(((pred - E) ** 2).mean()) - 0.0293) < 5e-4


@data
def test_data_rule():
    _, cols, L, _, _, _ = load_data()
    atoms = [int(c[1:]) for c in cols]
    rule = occurrence_rule(L, states={"Mn+3.4", "Ni+3.1", "Co+4.1"})
    assert [atoms[i] for i in rule.sites_of("Mn+3.4")] == [70, 72, 75, 76, 79]
    assert [atoms[i] for i in rule.sites_of("Ni+3.1")] == [81, 85, 86, 87]
    assert [atoms[i] for i in rule.sites_of("Co+4.1")] == [4]


@data
def test_data_classify_outcar():
    f = os.path.join(DATA, "outcar", "OUTCAR")
    if not os.path.exists(f):
        pytest.skip("no outcar/OUTCAR")
    atoms = list(range(1, 17)) + list(range(65, 97))
    el = {a: "Co" if a <= 16 else "Mn" if a <= 80 else "Ni" for a in atoms}
    lab = lb.labels_from_outcar(f, el, {"Mn": 0.70, "Co": 0.80, "Ni": 0.90})
    assert [lab[a] for a in atoms] == open(os.path.join(DATA, "outcar", "target.states")).read().split()
