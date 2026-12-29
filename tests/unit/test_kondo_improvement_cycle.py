"""Selection and physical-split safeguards for the improvement cycle."""
import dataclasses

import numpy as np
import pytest

from scripts.kondo_improvement_cycle import CANDIDATES, check_splits, select_candidate
from tests import support


def test_selection_uses_average_across_seeds_not_best_single_run():
    rows = [dict(candidate=c["name"], mae=10.0)
            for c in CANDIDATES for _ in range(2)]
    rows[0]["mae"], rows[1]["mae"] = 0.0, 100.0
    rows[2]["mae"], rows[3]["mae"] = 5.0, 5.0
    assert select_candidate(rows)[0] == "lower_lr"


def test_missing_candidate_scores_are_rejected():
    with pytest.raises(ValueError):
        select_candidate([dict(candidate="baseline", mae=1.0)])


def test_overlapping_physical_trajectories_are_rejected():
    dataset = support.toy_dataset()
    dataset = dataclasses.replace(
        dataset, trajectory_id=np.zeros(len(dataset.sequences), dtype=np.int64))
    with pytest.raises(ValueError):
        check_splits(dataset)
