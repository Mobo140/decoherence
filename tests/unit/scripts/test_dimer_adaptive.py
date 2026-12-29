from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dimer_adaptive as study
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.physics.dimer_modes import dimer_rates


def test_adaptive_selector_sees_only_first_stage(monkeypatch):
    seen = []
    def choose(measurement, rates, counts, budget):
        seen.append((measurement, rates, counts.copy(), budget))
        # Mutation must not alter the shared first-stage data.
        counts[:] = 0
        return SimpleNamespace(total_counts=study.uniform_totals(budget, 7), status='optimized')
    monkeypatch.setattr(study, 'choose_allocation', choose)
    rates = dimer_rates(.8, .1, .2, .5)
    measurement = build_measurement_map(rates, protocol_cells('seven'))
    stage = np.full((7, 4), 45, dtype=int)
    plan, status = study.adaptive_plan(measurement, rates, stage, 6300)
    assert status == 'optimized' and plan.sum() == 6300
    assert len(seen) == 1 and len(seen[0]) == 4
    assert np.all(stage == 45)


def test_invalid_allocation_and_estimator_fallback(monkeypatch):
    rates = dimer_rates(.8, .1, .2, .5)
    measurement = build_measurement_map(rates, protocol_cells('seven'))
    monkeypatch.setattr(study, 'choose_allocation', lambda *args: SimpleNamespace(
        total_counts=np.zeros(7), status='optimized'))
    stage = np.full((7, 4), 45, dtype=int)
    plan, status = study.adaptive_plan(measurement, rates, stage, 6300)
    assert status.startswith('uniform_fallback')
    np.testing.assert_array_equal(plan, study.uniform_totals(6300, 7))
    class Bad:
        def estimate(self, counts, method):
            raise ValueError('bad fit')
    result, fallback = study.estimate_pooled(Bad(), rates, np.zeros((2, 7, 4)), 77.)
    np.testing.assert_array_equal(result, [77., 77.])
    assert fallback.all()


def test_stage1_shared_and_policy_budgets_are_exact(monkeypatch):
    monkeypatch.setattr(study, 'adaptive_plan', lambda m, r, c, b: (
        study.uniform_totals(b, len(m.cells)), 'optimized'))
    rho = study.states_for(11, 1, 0, 0, 3)
    rates = dimer_rates(.4, .1, .2, 0.)
    row = study.sample_design(11, 0, 0, rho, rates, 'seven', 6300,
                              study.uniform_totals(6300, 7), 'optimized', 100.)
    np.testing.assert_array_equal(row['stage1'].sum(-1), np.full((3, 7), 180))
    assert np.all(row['pooled'] >= row['stage1'][:, None])
    np.testing.assert_array_equal(row['pooled'].sum(-1), row['plans'])
    assert np.all(row['plans'].sum(-1) == 6300)
    # Equal plans do not imply shared second-stage random draws.
    assert not np.array_equal(row['pooled'][:, 0], row['pooled'][:, 1])


def test_stratified_bootstrap_preserves_paired_differences():
    deltas = [np.array([3., 3., 3.]), np.array([-1., -1.])]
    result = study.stratified_bootstrap(deltas, 10, n_resamples=25)
    assert result['estimate'] == pytest.approx(1.)
    assert result['percentile_95'] == pytest.approx([1., 1.])


def test_raw_hash_and_shared_stage_validation(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(study, 'LIBRARY_N', 2)
    monkeypatch.setitem(study.N_PER_STRATUM, 'pilot', 2)
    strata = np.array([(j, k) for j in range(3) for k in range(3)])
    library = {'strata': strata, 'states': np.zeros((9, 2, 4, 4), complex),
               'truth': np.full((9, 2), 100.), 'median': np.full(9, 100.)}
    data = {'strata': np.repeat(strata, 2, axis=0), 'state_index': np.tile(np.arange(2), 9),
            'states': np.zeros((18, 4, 4), complex), 'truth': np.full(18, 100.)}
    for design in study.DESIGNS:
        cells = len(protocol_cells(design))
        for budget in study.BUDGETS:
            suffix = f'{design}_b{budget}'
            total = study.uniform_totals(budget, cells)
            pilot = study.uniform_totals(budget//5, cells)
            library[f'plan_{suffix}'] = np.tile(total, (9, 1))
            library[f'status_{suffix}'] = np.full(9, 'optimized')
            stage = np.zeros((18, cells, 4), dtype=np.uint32)
            stage[:, :, 0] = pilot
            pooled = np.zeros((18, 3, cells, 4), dtype=np.uint32)
            pooled[:, :, :, 0] = total
            data[f'stage1_{suffix}'] = stage
            data[f'pooled_{suffix}'] = pooled
            data[f'plans_{suffix}'] = np.tile(total, (18, 3, 1))
            data[f'allocation_status_{suffix}'] = np.tile(np.array(['optimized', 'optimized', 'uniform'], dtype='U80'), (18, 1))
            data[f'prediction_{suffix}'] = np.full((18, 3), 100.)
            data[f'forecast_fallback_{suffix}'] = np.zeros((18, 3), dtype=bool)
    libpath, datapath = tmp_path/'library.npz', tmp_path/'seed_152701.npz'
    np.savez_compressed(libpath, **library)
    np.savez_compressed(datapath, **data)
    manifest = {'phase': 'pilot', 'seeds': [152701], 'n_per_stratum': 2,
                'budgets': list(study.BUDGETS), 'primary_budget': 63000,
                'budget_roles': {'63000': 'primary', '6300': 'stress'},
                'raw_sha256': {x.name: study.digest(x) for x in (libpath, datapath)}}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    _, _, rows = study.validated_arrays(tmp_path)
    assert len(rows[152701]['truth']) == 18
    datapath.write_bytes(datapath.read_bytes() + b'x')
    with pytest.raises(ValueError, match='hash mismatch'):
        study.validated_arrays(tmp_path)
    data['allocation_status_seven_b6300'][0, 0] = 'invalid'
    np.savez_compressed(datapath, **data)
    manifest['raw_sha256'][datapath.name] = study.digest(datapath)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='invalid adaptive status'):
        study.validated_arrays(tmp_path)
    data['allocation_status_seven_b6300'][0, 0] = 'uniform_fallback: fail'
    data['plans_seven_b6300'][0, 0, 0] += 1
    data['plans_seven_b6300'][0, 0, 1] -= 1
    data['pooled_seven_b6300'][0, 0, 0, 0] += 1
    data['pooled_seven_b6300'][0, 0, 1, 0] -= 1
    np.savez_compressed(datapath, **data)
    manifest['raw_sha256'][datapath.name] = study.digest(datapath)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='invalid adaptive status or fallback plan'):
        study.validated_arrays(tmp_path)
    data['allocation_status_seven_b6300'][0, 0] = 'optimized'
    data['plans_seven_b6300'][0, 0, 0] -= 1
    data['plans_seven_b6300'][0, 0, 1] += 1
    data['pooled_seven_b6300'][0, 0, 0, 0] -= 1
    data['pooled_seven_b6300'][0, 0, 1, 0] += 1
    data['stage1_seven_b6300'][0, 0, 0] += 1
    np.savez_compressed(datapath, **data)
    manifest['raw_sha256'][datapath.name] = study.digest(datapath)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='invalid stage counts'):
        study.validated_arrays(tmp_path)


def test_draw_cells_rejects_bad_probabilities_and_handles_roundoff():
    rng = np.random.default_rng(1)
    result = study.draw_cells([[-1e-12, .5, .5, 0]], [10], rng)
    assert result.sum() == 10
    for probabilities in ([[np.nan, 0, 0, 1]], [[-.01, .5, .5, .01]], [[.1, .1, .1, .1]]):
        with pytest.raises(ValueError):
            study.draw_cells(probabilities, [10], rng)


def test_one_fit_failure_does_not_change_other_cases(monkeypatch):
    class SometimesBad:
        def estimate(self, counts, method):
            if counts[0, 0, 0] == 0:
                raise ValueError('bad case')
            return np.ones((1, 12))
    monkeypatch.setattr(study, 'estimate_times', lambda coords, rates, median: (
        np.array([42.]), np.array([False])))
    counts = np.zeros((2, 7, 4), dtype=int)
    counts[1, 0, 0] = 1
    values, flags = study.estimate_pooled(SometimesBad(), None, counts, 77.)
    np.testing.assert_array_equal(values, [77., 42.])
    assert flags.tolist() == [True, False]
