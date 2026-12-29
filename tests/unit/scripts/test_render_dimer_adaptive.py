import json
from pathlib import Path

import numpy as np
import pytest

from scripts.render_dimer_adaptive import paired_interval, prepare, render


def synthetic(root):
    folder = root/'adaptive_pilot'
    folder.mkdir(parents=True)
    manifest = {'phase': 'pilot', 'budgets': [63000, 6300], 'bootstrap_seed': 152719,
                'bootstrap_resamples': 5000, 'seeds': [1, 2], 'J': [.4, .8, 1.2],
                'k': [0., .5, 1.], 'n_per_stratum': 4,
                'policies': ['adaptive', 'prior', 'uniform']}
    (folder/'manifest.json').write_text(json.dumps(manifest))
    rng = np.random.default_rng(42)
    strata = np.repeat(np.array([(j, k) for j in range(3) for k in range(3)]), 4, axis=0)
    deltas = []
    for seed in manifest['seeds']:
        truth = rng.uniform(10, 100, len(strata))
        forecasts = truth[:, None] + rng.normal(size=(len(strata), 3))
        plans = np.full((len(strata), 3, 7), 9000)
        plans[:, 0, 0] += 1000; plans[:, 0, 1] -= 1000
        delta = abs(forecasts[:, 0]-truth)-abs(forecasts[:, 1]-truth)
        deltas.extend(delta[(strata[:, 0] == j) & (strata[:, 1] == k)]
                      for j in range(3) for k in range(3))
        np.savez(folder/f'seed_{seed}.npz', truth=truth, strata=strata,
                 plans_seven_b63000=plans, prediction_seven_b63000=forecasts)
    estimate, ci = paired_interval(deltas, seed=152719)
    summary = {'63000': {'contrasts': {'seven_adaptive_minus_seven_prior': {
        'estimate': estimate, 'percentile_95': ci.tolist()}}}}
    (folder/'summary.json').write_text(json.dumps(summary))
    return folder, deltas


def test_data_summary_preserves_pairing_and_matches_runner(tmp_path):
    folder, deltas = synthetic(tmp_path)
    result = prepare(folder, 'pilot')
    expected = paired_interval(deltas, seed=152719)
    assert result['n'] == 72
    assert result['pooled'][0] == pytest.approx(expected[0], abs=1e-12)
    np.testing.assert_allclose(result['pooled'][1], expected[1], atol=1e-12)
    assert result['per_group'][1][2][0] == pytest.approx(np.mean([deltas[5].mean(), deltas[14].mean()]))
    np.testing.assert_allclose(result['spread'][1, 0], 10000/63000)
    assert result['prior_median'][0] == pytest.approx(1/7)


def test_bilingual_pilot_export_and_invalid_summary(tmp_path):
    folder, _ = synthetic(tmp_path)
    out = tmp_path/'figures'
    render(tmp_path, 'pilot', out, preview=True)
    for language in ('en', 'ru'):
        for extension in ('pdf', 'png'):
            assert (out/f'dimer_adaptive_{language}.{extension}').stat().st_size > 1000
    with pytest.raises(FileExistsError):
        render(tmp_path, 'pilot', out, preview=True)
    summary = json.loads((folder/'summary.json').read_text())
    summary['63000']['contrasts']['seven_adaptive_minus_seven_prior']['percentile_95'][0] += 1
    (folder/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='disagrees'):
        prepare(folder, 'pilot')


def test_reject_bad_source_and_invalid_paired_data(tmp_path):
    folder, _ = synthetic(tmp_path)
    with pytest.raises(ValueError, match='phase'):
        prepare(folder, 'final')
    with pytest.raises(ValueError):
        paired_interval([np.array([])], seed=1)
    with pytest.raises(ValueError):
        paired_interval([np.array([np.nan])], seed=1)
