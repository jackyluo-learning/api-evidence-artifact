import numpy as np
import pytest

from experiments.prompt_interventions.metrics import vector_metrics


def test_identity_and_scalar_change_separate_direction_from_magnitude():
    a = np.array([1., -2., 4.])
    identity = vector_metrics(a, a)
    assert identity["cosine_fp64"] == pytest.approx(1)
    assert identity["pearson"] == pytest.approx(1)
    assert identity["relative_l2"] == 0
    assert identity["relative_l1"] == 0
    scaled = vector_metrics(2 * a, a)
    assert scaled["cosine_fp64"] == pytest.approx(1)
    assert scaled["pearson"] == pytest.approx(1)
    assert scaled["relative_l2"] == pytest.approx(1)
    assert scaled["relative_l1"] == pytest.approx(1)
    assert scaled["relative_l2_similarity"] == pytest.approx(.5)


def test_coordinate_shift_and_undefined_pearson():
    a = np.array([1., -2., 4.])
    shifted = vector_metrics(a + 3, a)
    assert shifted["pearson"] == pytest.approx(1)
    assert shifted["cosine_fp64"] < 1
    assert vector_metrics([2., 2., 2.], a)["pearson"] is None
    with pytest.raises(ValueError):
        vector_metrics([0., 0., 0.], a)
    with pytest.raises(ValueError):
        vector_metrics([np.nan, 1., 2.], a)


def test_near_identity_distance_is_measured_directly():
    a = np.array([1., 2., 3.], dtype=np.float32)
    x = a.copy()
    x[0] += 1e-6
    m = vector_metrics(x, a)
    assert m["relative_l2"] > 0
    assert m["relative_l1"] > 0
    assert m["relative_l2"] == pytest.approx(np.linalg.norm(x.astype(float) - a) / np.linalg.norm(a.astype(float)))
