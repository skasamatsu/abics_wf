import numpy as np
import pytest

from abics.exception import InputError
from abics.applications.spin_quasi_anneal.params import SpinQAParams
from abics.applications.spin_quasi_anneal.model_setup import dft_spinQA


def test_defaults():
    p = SpinQAParams.from_dict(None)
    assert p.perturb_distance == 0.5
    assert p.moveinout_distance == 0.5
    assert p.perturb_species == ["Ni", "Mn", "Co", "Fe", "Ti", "Nb"]
    assert p.trial_weights == {"perturb": 1.0, "moveinout": 1.0, "spinflip": 0.0, "setstate": 0.0}


def test_override():
    p = SpinQAParams.from_dict(
        {
            "perturb_distance": 0.1,
            "moveinout_distance": 0.2,
            "perturb_species": ["Ni"],
            "trial_weights": {"perturb": 2, "spinflip": 1},
        }
    )
    assert p.perturb_distance == 0.1
    assert p.moveinout_distance == 0.2
    assert p.perturb_species == ["Ni"]
    assert p.trial_weights == {"perturb": 2.0, "moveinout": 0.0, "spinflip": 1.0, "setstate": 0.0}
    m = dft_spinQA(
        None,
        p.perturb_distance,
        p.moveinout_distance,
        p.perturb_species,
        p.trial_weights,
    )
    assert np.isclose(m.trial_probs.sum(), 1.0)
    # trial types with zero weight are dropped from the active set
    assert "moveinout" not in m.trial_types


@pytest.mark.parametrize(
    "d",
    [
        {"perturb_distance": -1},
        {"perturb_species": []},
        {"perturb_species": "Ni"},
        {"trial_weights": {"foo": 1}},
        {"trial_weights": {"perturb": 0}},
        {"bogus": 1},
    ],
)
def test_invalid(d):
    with pytest.raises(InputError):
        SpinQAParams.from_dict(d)
