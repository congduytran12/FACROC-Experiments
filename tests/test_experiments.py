"""Re-run one experiment on the committed data and check that the README example still matches."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def student_mat(tmp_path_factory):
    from facroc_experiments import facroc_experiment

    return facroc_experiment(
        dataset=str(ROOT / "data-encoded" / "student-mat-encode.csv"),
        clustering_result=str(ROOT / "clustering" / "student-mat-clustering.csv"),
        figure_out=str(tmp_path_factory.mktemp("figures") / "student-mat.facroc.pdf"),
        protected_attr="gender",
        protected_group="F",
        non_protected_group="M",
        protected_label="Female",
        non_protected_label="Male",
    )


def test_all_metrics_are_reported(student_mat):
    assert set(student_mat) == {"facroc", "aucc", "balance", "silhouette", "proportionality"}


def test_metrics_stay_within_their_ranges(student_mat):
    assert 0.0 <= student_mat["facroc"] <= 1.0
    assert 0.0 <= student_mat["aucc"] <= 1.0
    assert 0.0 <= student_mat["balance"] <= 1.0
    assert -1.0 <= student_mat["silhouette"] <= 1.0
    assert student_mat["proportionality"] >= 1.0


def test_readme_example_output_is_current(student_mat):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split("**Example Output:**", 1)[1].split("```")[1]
    shown = {
        name.lower(): float(value)
        for name, value in re.findall(r"^\s*(FACROC|AUCC|Balance|Silhouette|Proportionality):\s*(-?\d+\.\d+)", block, re.M)
    }
    assert set(shown) == set(student_mat)
    for name, value in shown.items():
        assert student_mat[name] == pytest.approx(value, abs=1e-4), name
