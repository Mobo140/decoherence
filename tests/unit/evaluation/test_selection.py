"""Incomplete repeats and non-finite validation scores cannot select an arm."""
import pytest

from src.evaluation.selection import select_validation


def rows():
    return [dict(seed=s, arm=a, mae=v)
            for s in (1, 2) for a, v in (("baseline", 2.), ("candidate", 1.))]


def test_selection_uses_all_declared_repeats():
    result = select_validation(rows(), ("baseline", "candidate"), (1, 2))
    assert result["selected"] == "candidate"
    assert result["validation_means"] == {"baseline": 2., "candidate": 1.}


@pytest.mark.parametrize("bad", [rows()[:-1], rows() + [rows()[0]],
    [dict(r, mae=float("nan")) if i == 0 else r for i, r in enumerate(rows())]])
def test_invalid_selection_rejected(bad):
    with pytest.raises(ValueError):
        select_validation(bad, ("baseline", "candidate"), (1, 2))
