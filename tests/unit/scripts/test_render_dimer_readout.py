import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from scripts.render_dimer_readout import (budget_contrasts, forecast_data, paired_interval,
                                          plot_limits, render)
from src.physics.dimer_modes import coherence_coordinates, dimer_rates, threshold_time


def fixture_inputs(base):
    root = base/'source'
    for folder in ('calibrated_pilot', 'window_pilot', 'probe_pilot'):
        (root/folder).mkdir(parents=True)
    calibrated = root/'calibrated_pilot'
    budgets = [6300, 12600, 25200]
    (calibrated/'manifest.json').write_text(json.dumps({'budgets': budgets}))
    rng = np.random.default_rng(1)
    all_budget = []
    for seed in range(2):
        n = 16
        strata = np.array([[i//8, 0, 0] for i in range(n)])
        data = {'strata': strata, 'truth': np.full(n, 100.)}
        for b in budgets:
            baseline = rng.normal(100, 4, n)
            data[f'prediction_b{b}_nine_gls'] = baseline
            for method, scale in [('five_gls', 2.), ('six_gls', 1.), ('seven_gls', .5), ('three_pure', .8)]:
                data[f'prediction_b{b}_{method}'] = baseline+scale
        np.savez(calibrated/f'seed_{seed}.npz', **data)
        all_budget.append(data)
    summary = {'metrics': {}}
    for budget in budgets:
        summary['metrics'][str(budget)] = {'ensemble': {}}
        for ensemble, label in enumerate(('pure', 'mixed')):
            rows = {}
            for method in ('five_gls', 'six_gls', 'seven_gls', 'three_pure'):
                loss = np.concatenate([abs(d[f'prediction_b{budget}_{method}'][d['strata'][:, 0] == ensemble]
                                           - d['truth'][d['strata'][:, 0] == ensemble]) for d in all_budget])
                rows[method] = {'n': len(loss), 'mae': float(loss.mean())}
            summary['metrics'][str(budget)]['ensemble'][label] = rows
            strata = [abs(d[f'prediction_b{budget}_five_gls'][d['strata'][:, 0] == ensemble]
                          - d['truth'][d['strata'][:, 0] == ensemble])
                      - abs(d[f'prediction_b{budget}_nine_gls'][d['strata'][:, 0] == ensemble]
                            - d['truth'][d['strata'][:, 0] == ensemble]) for d in all_budget]
            rng_ci = np.random.default_rng(np.random.SeedSequence(152603, spawn_key=(30, budget, ensemble)))
            estimate, ci = paired_interval(strata, rng_ci)
            summary['metrics'][str(budget)].setdefault('five_gls_minus_nine_gls', {})[label] = {
                'estimate': estimate, 'percentile_95': ci.tolist()}
    (calibrated/'summary.json').write_text(json.dumps(summary))
    window = root/'window_pilot'
    deltas = []
    for seed in range(3):
        truth = rng.uniform(30, 200, 30)
        fitted = truth+rng.normal(0, 8, 30)
        slope = truth+rng.normal(0, 16, 30)
        transformer = truth[:, None]+rng.normal(0, 12, (30, 3))
        deltas.append(abs(fitted-truth)-np.mean(abs(transformer-truth[:, None]), axis=1))
        np.savez(window/f'seed_{seed}.npz', continuous=truth,
                 continuous_defined=np.ones(30, bool), continuous_censored=np.zeros(30, bool),
                 window_fit=fitted, physics_large=slope, large3200=transformer)
    point, interval = paired_interval(deltas, np.random.default_rng(152659))
    (window/'summary.json').write_text(json.dumps({'targets': {'continuous': {
        'paired_window_fit_minus_large_mean_loss': {'estimate': point, 'percentile_95': interval.tolist()}}}}))
    groups = {}
    for ensemble in ('mixed', 'pure'):
        for path in ('constant', 'ou'):
            for i, budget in enumerate(budgets):
                groups[f'{ensemble}/{path}/{budget}/five/all'] = {
                    'paired_delta_mae_free_minus_unit': float(i-1), 'paired_delta_percentile_95': [i-2, i]}
    (root/'probe_pilot'/'metrics.json').write_text(json.dumps({'groups': groups}))
    a = np.eye(4, dtype=complex)/4
    a[0, 1] = a[1, 0] = .06
    b = a.copy(); b[1, 3], b[3, 1] = .09j, -.09j
    rates = dimer_rates(.8, .1, .2, .5)
    ts = [float(threshold_time(coherence_coordinates(x), rates)) for x in (a, b)]
    paths = [{'future_eta': eta, 'threshold_time': 20+(ts[1]-20)/eta,
              'dense_root': 20+(ts[1]-20)/eta} for eta in (.5, 2.)]
    theory = {'counterexamples': {'parallel_thresholds': ts}, 'future_intensity_witness': {
        'J': .8, 'k': .5, 'horizon': 20., 'prefix_density_max_differences': [0.], 'paths': paths}}
    source = base/'theory.json'; source.write_text(json.dumps(theory))
    return root, source


def test_paired_statistics_and_individual_ecdf():
    point, interval = paired_interval([np.array([2., 2.]), np.array([4., 4.])], np.random.default_rng(1))
    assert point == 3 and np.array_equal(interval, [3, 3])
    with tempfile.TemporaryDirectory() as temp:
        root, _ = fixture_inputs(Path(temp))
        budgets, contrasts = budget_contrasts(root/'calibrated_pilot', draws=100)
        assert len(budgets) == 3 and 'three_pure' not in contrasts['mixed'][budgets[0]]
        x, curves, per, pooled, seeds = forecast_data(root/'window_pilot', draws=100)
        assert x[0] == 0 and all(np.all(np.diff(y) >= 0) and y[-1] == 1 for y in curves.values())
        assert len(per) == 3 and len(seeds) == 3 and np.isfinite(pooled[0])


def test_bilingual_pilot_export_and_theory_validation():
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        root, theory = fixture_inputs(base)
        out = base/'plots'
        render(root, theory, out, 'pilot', preview=True)
        for stem in ('limits', 'budget', 'forecast', 'probe'):
            for language in ('en', 'ru'):
                for ext in ('pdf', 'png'):
                    path = out/f'dimer_{stem}_{language}.{ext}'
                    assert path.stat().st_size > 1000
        with pytest.raises(FileExistsError):
            render(root, theory, out, 'pilot')
        data = json.loads(theory.read_text())
        data['future_intensity_witness']['paths'][0]['dense_root'] += 1
        with pytest.raises(ValueError, match='dense'):
            plot_limits(data, out, 'en')


def test_missing_sources_do_not_create_output():
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        with pytest.raises(FileNotFoundError):
            render(base/'absent', base/'absent.json', base/'out', 'pilot')
        assert not (base/'out').exists()
