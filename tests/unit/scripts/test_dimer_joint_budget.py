"""Small synthetic tests; no pilot or final data is generated."""
import numpy as np
import pytest

from scripts import dimer_joint_budget as study
from src.evaluation.dimer_generator import reference_probabilities


def test_integer_budget_and_shot_time():
    for budget in (6300, 63000):
        for f in study.FRACTIONS:
            for r in study.RATIOS:
                for cells in (5, 7, 9):
                    n, a, b = study.allocation(budget, f, r, cells)
                    assert n * cells + a + b == budget
    with pytest.raises(ValueError):
        study.allocation(101, .2, .5, 7)
    assert study.acquisition_cost('five', 10, 4, 3, 20) == 72
    assert study.acquisition_cost('seven', 10, 4, 3, 20) == 62


def test_keyed_cases_bin_limits_and_grid():
    a = study.make_cases(9, 2)
    b = study.make_cases(9, 2)
    assert np.array_equal(a['states'], b['states'])
    for row, (ji, ki) in enumerate(a['strata']):
        assert .4 + .8 * ji / 3 <= a['J'][row] < .4 + .8 * (ji + 1) / 3
        assert ki / 3 <= a['k'][row] < (ki + 1) / 3
    assert np.allclose(np.trace(a['states'], axis1=1, axis2=2), 1)
    grid = study.make_cases(9, 1, grid=True)
    assert np.array_equal(grid['J'], np.repeat([.4, .8, 1.2], 3))
    assert np.array_equal(grid['k'], np.tile([0, .5, 1], 3))


def test_nested_target_counts_and_no_truth_dependency():
    cases = study.make_cases(7, 1)
    for name in study.DESIGNS:
        base, full = study.nested_target_counts(name, cases, 6300, .4, 7, 0)
        assert np.all(full >= base)
        assert np.all(base.sum(axis=(1, 2)) == 3780)
        assert np.all(full.sum(axis=(1, 2)) == 6300)
        alternate = {**cases, 'truth': np.full(len(base), -999.)}
        again, _ = study.nested_target_counts(name, alternate, 6300, .4, 7, 0)
        assert np.array_equal(base, again)


def test_reference_estimator_and_paired_designs():
    cases = study.make_cases(33, 1)
    p = reference_probabilities(cases['J'], cases['k'], 20)
    # Synthetic fractional expectations are sampled, as in the actual experiment.
    first = study.sample_cells(p[:, :1], 126, 33, cases['strata'], cases['state_index'], 1)
    second = study.sample_cells(p[:, 1:], 1134, 33, cases['strata'], cases['state_index'], 2)
    refs = np.concatenate((first, second), axis=1)
    result = study.evaluate_paired_designs(cases, 6300, .2, refs, 20, 33, 1)
    for name in study.DESIGNS:
        arm = result[name]
        assert np.all(np.isfinite(arm['estimated_reduced'].time))
        assert np.all(arm['target_full'] >= arm['target_reduced'])
        assert np.all(arm['target_reduced'].sum(axis=(1, 2)) + refs.sum(axis=(1, 2)) == 6300)


def test_summary_selection_tie_order():
    n = 2
    shape = (4, 3, 3, n)
    data = {'truth': np.ones(n), 'forecast': np.ones(shape)}
    for field in ('fallback', 'J_boundary', 'k_boundary', 'moment_clipped'):
        data[field] = np.zeros(shape, dtype=bool)
    summary = study.summarize(data)
    assert len(summary['candidates']) == 36
    assert (summary['winner']['delay'], summary['winner']['fraction'],
            summary['winner']['ratio']) == (20, .2, .1)
    assert summary['early_winner'] == summary['winner']


def test_small_synthetic_pilot_shared_counts_and_totals():
    data = study.pilot_arrays(seed=43, n=1)
    assert data['target_counts'].shape == (4, 9, 7, 4)
    assert data['reference_first'].shape == (4, 3, 9, 4)
    assert data['reference_second'].shape == (4, 3, 3, 9, 4)
    assert data['forecast'].shape == (4, 3, 3, 9)
    for fi, fraction in enumerate(study.FRACTIONS):
        for ri, ratio in enumerate(study.RATIOS):
            target, first, second = study.allocation(63000, fraction, ratio, 7)
            assert np.all(data['target_counts'][fi].sum(axis=-1) == target)
            assert np.all(data['reference_first'][fi, ri].sum(axis=-1) == first)
            assert np.all(data['reference_second'][fi, ri].sum(axis=-1) == second)
    assert np.all(np.isfinite(data['forecast']))


def test_output_directory_is_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'pilot_arrays', lambda: pytest.fail('must reserve first'))
    with pytest.raises(FileExistsError):
        study.run_pilot(tmp_path)


def test_shared_and_single_reference_primitives():
    cases = study.make_cases(53, 1)
    refs = study.sample_references(cases, 6300, .2, .1, 20, 53, 0)
    single = study.sample_single_reference(cases, 6300, .2, 53, 0)
    result = study.evaluate_paired_designs(cases, 6300, .2, refs, 20, 53, 0, single)
    assert np.all(refs.sum(axis=(1, 2)) == 1260)
    assert np.all(single.sum(axis=1) == 1260)
    assert np.all(np.isfinite(result['seven']['single_reference_estimated'].time))
    assert result['seven']['single_reference_shots_time'] == 630
    assert result['five']['shots_time_full_known'] == 1260
    assert np.all(np.isfinite(result['five']['single_reference_estimated'].time))
    assert result['five']['single_reference_shots_time'] == 1638


def test_synthetic_final_paired_bootstrap_and_boundaries(tmp_path):
    plan = {'overall': {'fraction': .2, 'ratio': .25, 'delay': 80},
            'early': {'fraction': .2, 'ratio': .1, 'delay': 20}}
    import json
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan))
    assert study.load_plan(path) == plan
    data = study.final_seed(67, 1, plan, grid=False)
    for budget in study.FINAL_BUDGETS:
        p = f'b{budget}_'
        assert np.all(data[p + 'overall_references'].sum(axis=(1, 2)) == budget * .2)
        assert np.array_equal(data[p + 'target_reduced7'], data[p + 'early_target_reduced7'])
        for method in study.METHODS:
            assert np.all(np.isfinite(data[p + method]))
    summary = study.summarize_final({67: data}, 'final', draws=100)
    for budget in study.FINAL_BUDGETS:
        result = summary['budgets'][str(budget)]
        assert len(result['contrasts']) == 9
        assert all(len(x['mae_ci95']) == 2 for x in result['methods'].values())
        assert ('bonferroni_9_ci' in result['contrasts']['paid7_minus_full7']) == (budget == 63000)
    assert study.allocation(6300, .2, .25, 7)[1] == 315
    plan['early']['delay'] = 80
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        study.load_plan(path)


def test_bootstrap_reuses_indices_across_columns():
    groups = [np.column_stack((np.arange(5.) + i, 2 * (np.arange(5.) + i)))
              for i in range(3)]
    draws = study.paired_draws(groups, np.random.default_rng(99), 101, block=7)
    assert np.allclose(draws[:, 1], 2 * draws[:, 0])


def test_reference_streams_shared_only_as_specified():
    cases = study.make_cases(83, 1)
    early = study.sample_references(cases, 6300, .2, .25, 20, 83, 0)
    later = study.sample_references(cases, 6300, .2, .25, 80, 83, 0)
    other = study.sample_references(cases, 6300, .2, .5, 20, 83, 0)
    assert np.array_equal(early[:, 0], later[:, 0])
    assert not np.array_equal(early[:, 1], later[:, 1])
    assert not np.array_equal(early[:, 0], other[:, 0])
    assert not np.array_equal(early[:, 1], other[:, 1])


def test_grid_manifest_only_reports_run_arms(tmp_path, monkeypatch):
    import json

    plan = {'overall': {'fraction': .2, 'ratio': .25, 'delay': 80},
            'early': {'fraction': .4, 'ratio': .1, 'delay': 20}}
    plan_path = tmp_path / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setitem(study.FINAL_SEEDS, 'grid', (67,))
    monkeypatch.setattr(study, 'final_seed', lambda *args, **kwargs: {'example': np.ones(1)})
    monkeypatch.setattr(study, 'summarize_final', lambda *args, **kwargs: {})
    out = tmp_path / 'synthetic'
    study.run_final('grid', out, plan_path)
    manifest = json.loads((out / 'manifest.json').read_text())
    assert 'fixed J=' in manifest['generator_and_state']
    assert manifest['reference_first_delay'] == .5
    for allocation in manifest['allocation_and_shots_time'].values():
        assert set(allocation['early']) == {'seven'}
        assert set(allocation['overall']) == {'five', 'seven', 'nine'}
        assert allocation['overall']['five']['single_reference_total'] > 0
        assert 'full_known_total' not in allocation['early']['seven']
