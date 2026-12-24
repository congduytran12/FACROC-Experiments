import numpy as np
import pytest

from facroc import compute_facroc, interpolate_roc_fun


def curve(fpr, tpr, aucc=0.0):
    return {"fpr": np.asarray(fpr, dtype=float), "tpr": np.asarray(tpr, dtype=float), "aucc": aucc}


X = np.linspace(0, 1, 2001)
CHANCE = curve(X, X, aucc=0.5)  # the diagonal, area 1/2
CONCAVE = curve(X, np.sqrt(X), aucc=2 / 3)  # area under sqrt(x) on [0, 1] is 2/3


def test_identical_curves_are_perfectly_fair():
    assert compute_facroc(CONCAVE, CONCAVE, showPlot=False) == pytest.approx(0.0, abs=1e-9)


def test_area_between_curves_matches_the_analytic_value():
    # integral of (sqrt(x) - x) over [0, 1] is 2/3 - 1/2 = 1/6
    assert compute_facroc(CHANCE, CONCAVE, showPlot=False) == pytest.approx(1 / 6, abs=1e-3)


def test_value_does_not_depend_on_which_group_is_protected():
    assert compute_facroc(CHANCE, CONCAVE, showPlot=False) == pytest.approx(
        compute_facroc(CONCAVE, CHANCE, showPlot=False)
    )


@pytest.mark.parametrize("missing", ["fpr", "tpr", "aucc"])
def test_results_missing_a_key_are_rejected(missing):
    broken = {key: value for key, value in CHANCE.items() if key != missing}
    with pytest.raises(ValueError):
        compute_facroc(broken, CONCAVE, showPlot=False)
    with pytest.raises(ValueError):
        compute_facroc(CONCAVE, broken, showPlot=False)


def test_plot_is_written_to_the_requested_file(tmp_path):
    target = tmp_path / "facroc.pdf"
    value = compute_facroc(CHANCE, CONCAVE, showPlot=True, filename=str(target))
    assert target.exists() and target.stat().st_size > 0
    assert value == pytest.approx(1 / 6, abs=1e-3)


def test_interpolated_curve_runs_from_corner_to_corner_and_never_decreases():
    roc = interpolate_roc_fun(curve([0.2, 0.5, 0.8], [0.3, 0.7, 0.9]), n_grid=101)
    assert len(roc["x"]) == len(roc["y"]) == 101
    assert (roc["x"][0], roc["y"][0]) == (0, 0)
    assert (roc["x"][-1], roc["y"][-1]) == (1, 1)
    assert np.all(np.diff(roc["y"]) >= 0)


def test_curve_with_unequal_fpr_and_tpr_lengths_is_rejected():
    with pytest.raises(AssertionError):
        interpolate_roc_fun(curve([0.0, 1.0], [0.0, 0.5, 1.0]))
