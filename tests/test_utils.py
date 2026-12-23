import numpy as np
import pandas as pd
import pytest

from utils import calculate_balance, calculate_proportionality, calculate_silhouette_score


def blobs(per_cluster=40, spread=0.4, seed=0):
    rng = np.random.default_rng(seed)
    centers = [(0, 0), (8, 0), (0, 8)]
    data = np.vstack([rng.normal(c, spread, size=(per_cluster, 2)) for c in centers])
    labels = np.repeat(np.arange(len(centers)), per_cluster)
    return data, labels


def clustering_frame(labels):
    n = len(labels)
    return pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "cluster_id": labels,
            "protected_attribute": np.where(np.arange(n) % 2 == 0, "F", "M"),
        }
    )


def test_balance_is_the_ratio_in_the_worst_cluster():
    clustering = pd.DataFrame(
        {
            "id": range(1, 11),
            "cluster_id": [0] * 6 + [1] * 4,
            # cluster 0 has 3 F and 3 M (ratio 1), cluster 1 has 1 F and 3 M (ratio 1/3)
            "protected_attribute": ["F", "F", "F", "M", "M", "M", "F", "M", "M", "M"],
        }
    )
    assert calculate_balance(clustering) == pytest.approx(1 / 3)


def test_balance_is_zero_when_a_cluster_holds_only_one_group():
    clustering = pd.DataFrame(
        {"id": [1, 2, 3, 4], "cluster_id": [0, 0, 1, 1], "protected_attribute": ["F", "M", "F", "F"]}
    )
    assert calculate_balance(clustering) == 0.0


def test_silhouette_is_high_for_the_true_clusters_and_low_for_shuffled_labels():
    data, labels = blobs()
    shuffled = np.random.default_rng(0).permutation(labels)
    assert calculate_silhouette_score(data, labels) > 0.8
    assert calculate_silhouette_score(data, shuffled) < 0.1


def test_silhouette_of_a_single_cluster_is_defined_as_zero():
    data, _ = blobs()
    assert calculate_silhouette_score(data, np.zeros(len(data), dtype=int)) == 0.0


def line_points():
    """Two tight pairs on a line: {0, 1} and {10, 11}."""
    return np.array([[0.0], [1.0], [10.0], [11.0]])


def test_proportionality_of_the_natural_clustering_is_exactly_one():
    # pairs {0, 1} and {10, 11}; a new center at 0.5 would not bring any two points closer
    clustering = clustering_frame(np.array([0, 0, 1, 1]))
    value = calculate_proportionality(line_points(), clustering, audit_centers=np.array([[0.5]]))
    assert value == pytest.approx(1.0)


def test_proportionality_matches_a_hand_computed_value():
    # pairs {0, 10} and {1, 11} have centers 5 and 6, so every point is 5 away from its own center.
    # A center at 0.5 is 0.5 away from the points 0 and 1, a factor of 5 / 0.5 = 10 closer for both.
    clustering = clustering_frame(np.array([0, 1, 0, 1]))
    value = calculate_proportionality(line_points(), clustering, audit_centers=np.array([[0.5]]))
    assert value == pytest.approx(10.0)


def test_proportionality_is_never_below_one():
    data, labels = blobs()
    shuffled = np.random.default_rng(0).permutation(labels)
    for assignment in (labels, shuffled):
        assert calculate_proportionality(data, clustering_frame(assignment)) >= 1.0


def test_proportionality_is_larger_for_a_poor_clustering_of_the_same_blobs():
    data, labels = blobs()
    true_centers = np.array([[0, 0], [8, 0], [0, 8]])
    shuffled = np.random.default_rng(0).permutation(labels)
    good = calculate_proportionality(data, clustering_frame(labels), audit_centers=true_centers)
    poor = calculate_proportionality(data, clustering_frame(shuffled), audit_centers=true_centers)
    assert good == pytest.approx(1.0)
    assert poor > 2.0
