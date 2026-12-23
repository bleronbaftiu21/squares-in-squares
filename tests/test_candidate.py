import csv

from sqpack.construct.basic import grid
from sqpack.store.candidate import save_candidate
from sqpack.validate.certify import certify


def test_candidate_requires_certified_gain_and_keeps_incumbent(tmp_path):
    result = certify(grid(1))
    assert result.ok
    path = tmp_path / "n_0001.csv"
    assert not save_candidate(result, result.side + 1e-10, tmp_path)
    assert not path.exists()

    assert save_candidate(result, result.side + 1e-6, tmp_path)
    with path.open(newline="") as source:
        assert list(csv.reader(source)) == [
            ["square_id", "x", "y", "angle"],
            ["0", *result.rows[0]],
        ]
    assert not save_candidate(result, result.side + 1e-6, tmp_path)


def test_candidate_can_keep_any_strictly_better_certified_side(tmp_path):
    result = certify(grid(1))
    assert not save_candidate(result, result.side, tmp_path, min_gain=0)
    assert save_candidate(result, result.side + 1e-10, tmp_path, min_gain=0)
