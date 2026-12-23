import numpy as np
import pytest
from scipy.spatial.distance import pdist

from aucc import aucc


def blobs(spread=0.5, per_cluster=30, seed=0):
    """Three Gaussian clusters; a small spread keeps them far apart, a large one makes them overlap."""
    rng = np.random.default_rng(seed)
    centers = [(0, 0), (10, 0), (0, 10)]
    data = np.vstack([rng.normal(c, spread, size=(per_cluster, 2)) for c in centers])
    labels = np.repeat(np.arange(len(centers)), per_cluster)
    return data, labels


def area_under(curve_x, curve_y):
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2.0 only has trapz
    return trapezoid(curve_y, curve_x)


def test_well_separated_clusters_score_one():
    data, labels = blobs()
    assert aucc(labels, dataset=data) == pytest.approx(1.0)


def test_random_partition_scores_near_chance():
    data, _ = blobs()
    partition = np.random.default_rng(1).integers(0, 3, size=len(data))
    assert aucc(partition, dataset=data) == pytest.approx(0.5, abs=0.05)


def test_rates_form_a_valid_roc_curve_whose_area_is_the_aucc():
    data, labels = blobs(spread=2.0)  # overlapping clusters give a non-trivial curve
    result = aucc(labels, dataset=data, return_rates=True)
    fpr, tpr = result["fpr"], result["tpr"]
    assert (fpr[0], tpr[0]) == (0.0, 0.0)
    assert (fpr[-1], tpr[-1]) == (1.0, 1.0)
    assert np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0)
    assert area_under(fpr, tpr) == pytest.approx(result["aucc"], abs=1e-3)


def test_tied_distances_share_a_threshold_so_the_curve_area_is_the_aucc():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 4, size=(60, 2)).astype(float)  # grid points: many pairs are exactly the same distance apart
    labels = rng.integers(0, 3, size=60)
    result = aucc(labels, dataset=data, return_rates=True)
    assert area_under(result["fpr"], result["tpr"]) == pytest.approx(result["aucc"], abs=1e-9)
    assert np.all(np.diff(result["fpr"]) >= 0) and np.all(np.diff(result["tpr"]) >= 0)


def test_string_labels_give_the_same_score_as_integer_labels():
    data, labels = blobs(spread=2.0)
    names = np.array(["a", "b", "c"])[labels]
    assert aucc(names, dataset=data) == pytest.approx(aucc(labels, dataset=data))


def test_precomputed_distances_give_the_same_score_as_the_dataset():
    data, labels = blobs(spread=2.0)
    assert aucc(labels, distance=pdist(data)) == pytest.approx(aucc(labels, dataset=data))


def test_needs_a_dataset_or_a_distance():
    with pytest.raises(ValueError):
        aucc(np.array([0, 1, 0, 1]))


def test_rejects_both_a_dataset_and_a_distance():
    data, labels = blobs()
    with pytest.raises(ValueError):
        aucc(labels, dataset=data, distance=pdist(data))


def test_needs_a_partition():
    data, _ = blobs()
    with pytest.raises(ValueError):
        aucc(None, dataset=data)


def test_partition_and_dataset_must_have_the_same_length():
    data, labels = blobs()
    with pytest.raises(ValueError):
        aucc(labels[:-1], dataset=data)


def test_distance_vector_must_have_one_entry_per_pair():
    _, labels = blobs()
    with pytest.raises(ValueError):
        aucc(labels, distance=np.ones(10))
