"""Direction of regression penalties, independent selection and decision costs."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import kondo_loss_comparison as study
from src.evaluation.asymmetric import alarm_counts, timing_errors
from src.training.losses import QuantileLossFunction


def test_cost_counts_both_directions_in_physical_units():
    row = timing_errors([10, 10, 10], [12, 9, 10], over_weight=3)
    assert row['mae'] == pytest.approx(1)
    assert row['mean_over'] == pytest.approx(2/3)
    assert row['mean_under'] == pytest.approx(1/3)
    assert row['weighted_cost'] == pytest.approx(7/3)
    assert row['over_rate'] == pytest.approx(1/3)
    assert row['conditional_over'] == pytest.approx(2)


def test_lower_quantile_penalty_and_gradient_are_three_times_larger_for_overprediction():
    loss = QuantileLossFunction(.25)
    assert loss(np.array([12.]), np.array([10.])) == 3 * loss(np.array([8.]), np.array([10.]))
    pred = torch.tensor([12., 8.], requires_grad=True)
    loss.as_torch()(pred, torch.tensor([10., 10.])).backward()
    assert pred.grad.tolist() == pytest.approx([.375, -.125])


def test_quantile_constant_estimator_targets_lower_quantile_not_upper():
    y = np.arange(101.)
    loss = QuantileLossFunction(.25)
    costs = [loss(np.full_like(y, p), y) for p in y]
    assert np.argmin(costs) == 25


def test_alarm_exposes_cost_of_earlier_predictions_and_empty_denominators():
    row = alarm_counts([10, 10, 10], [8, 11, 10], [7, 9, 9], horizon=1)
    assert row == dict(n_positive=2, n_negative=1, n_premature=1, n_missed=1,
                       premature_rate=1., missed_rate=.5)
    assert alarm_counts([10], [8], [7])['missed_rate'] is None


def test_freeze_is_validation_only_and_can_choose_huber(tmp_path):
    p = dict(arms=study.ARMS, development_seeds=study.SEEDS, implementation_sha256={})
    (tmp_path/'protocol.json').write_text(json.dumps(p))
    for seed in study.SEEDS:
        root=tmp_path/str(seed);root.mkdir()
        (root/'validation.json').write_text(json.dumps([
            dict(seed=seed, arm=arm, weighted_cost=i+1) for i,arm in enumerate(study.ARMS)]))
        (root/'test.json').write_text('must not be read')
    study.freeze(SimpleNamespace(out=tmp_path))
    assert json.loads((tmp_path/'selection.json').read_text())['selected'] == 'huber'
    with pytest.raises(FileExistsError):
        study.freeze(SimpleNamespace(out=tmp_path))


def test_test_generation_cannot_start_without_frozen_selection(tmp_path, monkeypatch):
    (tmp_path/'protocol.json').write_text(json.dumps(dict(arms=study.ARMS,implementation_sha256={})))
    monkeypatch.setattr(study, 'fresh_test', lambda *args: pytest.fail('must not generate'))
    with pytest.raises(FileNotFoundError):
        study.evaluate(SimpleNamespace(out=tmp_path, seed=study.SEEDS[0]))


@pytest.mark.parametrize('actual,predicted', [([], []), ([1], [1,2]), ([float('nan')], [1])])
def test_reject_invalid_timing_arrays(actual,predicted):
    with pytest.raises(ValueError):
        timing_errors(actual,predicted)


def test_inference_revision_cannot_belong_to_another_protocol(tmp_path):
    (tmp_path/'protocol.json').write_text(json.dumps(dict(arms=study.ARMS,implementation_sha256={})))
    (tmp_path/'inference_revision.json').write_text(json.dumps(dict(
        protocol_sha256='different',implementation_sha256={})))
    with pytest.raises(ValueError,match='another protocol'):
        study.read_protocol(SimpleNamespace(out=tmp_path))
