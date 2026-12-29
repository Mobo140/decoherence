import numpy as np
import pytest

from scripts.aggregate_fixed_contrasts import bootstrap_contrast, mean_initialization_losses


def test_averages_individual_losses_not_predictions():
    predictions = np.array([[-3., 0, 3.], [1., 2., 3.]])
    truth = np.array([0., 0.])
    np.testing.assert_array_equal(mean_initialization_losses(predictions, truth), [2., 2.])
    assert np.abs(predictions.mean(axis=1)-truth)[0] == 0.
    with pytest.raises(ValueError):
        mean_initialization_losses(predictions[:, :2], truth)


def test_paired_cohort_weighting_and_intervals():
    deltas = [np.full(200, 3.), np.full(200, -1.)]
    ids = [np.arange(200), np.arange(200)]
    plain = bootstrap_contrast(deltas, ids, 1-.05/6, draws=100)
    stratified = bootstrap_contrast(deltas, ids, 1-.05/6, shape_stratified=True, draws=100)
    for result in (plain, stratified):
        assert result['estimate'] == pytest.approx(1.)
        assert result['percentile_95'] == pytest.approx([1., 1.])
        assert result['bonferroni_interval'] == pytest.approx([1., 1.])
    assert plain['bonferroni_confidence'] == pytest.approx(.9916666666666667)


def test_shape_strata_preserve_original_counts():
    ids = np.arange(200)
    values = (ids % 6).astype(float)
    report = bootstrap_contrast([values], [ids], None, shape_stratified=True, draws=100)
    assert report['estimate'] == pytest.approx(values.mean())
    assert report['percentile_95'] == pytest.approx([values.mean(), values.mean()])
    assert report['bonferroni_interval'] is None
    with pytest.raises(ValueError, match='every cyclic shape'):
        bootstrap_contrast([values[:5]], [ids[:5]], .975, shape_stratified=True, draws=10)


def test_cohort_metadata_and_all_initializations_are_checked(monkeypatch, tmp_path):
    from scripts import aggregate_fixed_contrasts as study
    ids = np.arange(200)
    source = {'trajectory_id': ids, 'censored': np.zeros(200, bool),
              'times': np.full(200, 2.), 'crossing': np.full(200, 10.)}
    def fake_archive(root, manifest, filename):
        if filename.startswith('test_inputs'):
            return source
        return {**source, 'a': np.full(200, 9.), 'b': np.full(200, 12.)}
    monkeypatch.setattr(study, 'archive', fake_archive)
    design = {'test_seeds': [17], 'model_seeds': [1, 2, 3]}
    cohorts, paths = study.load_cohorts(tmp_path, design, {}, 'B', ['a', 'b'])
    assert len(paths) == 4 and len(cohorts[0]['ids']) == 200
    np.testing.assert_array_equal(cohorts[0]['losses']['a'], np.ones(200))
    source['trajectory_id'] = ids[::-1]
    with pytest.raises(ValueError, match='unexpected IDs'):
        study.load_cohorts(tmp_path, design, {}, 'B', ['a', 'b'])


def test_output_refuses_legacy_results_and_existing_file(tmp_path, monkeypatch, capsys):
    import sys
    from scripts import aggregate_fixed_contrasts as study
    existing = tmp_path/'existing.json'
    existing.write_text('preserve')
    monkeypatch.setattr(sys, 'argv', ['runner', '--output', str(existing)])
    with pytest.raises(SystemExit) as exc:
        study.main()
    assert exc.value.code == 2 and existing.read_text() == 'preserve'
    monkeypatch.setattr(sys, 'argv', ['runner', '--output', 'experiments/results/blocked.json'])
    with pytest.raises(SystemExit) as exc:
        study.main()
    assert exc.value.code == 2
