import json
from pathlib import Path

import numpy as np
import pytest

from scripts.verify_dimer_evidence import (agreement, array_hash, bonferroni, file_hash,
                                           paired_bootstrap, validate_window)


def test_bootstrap_matches_runner_draw_order_and_pairing():
    groups = [np.array([1., 2., 4.]), np.array([-3., 1., 8., 2., 5.])]
    rng = np.random.default_rng(42)
    expected = np.zeros(5000)
    for group in groups:
        idx = rng.integers(0, len(group), size=(5000, len(group)))
        expected += np.mean(group[idx], axis=1)
    expected /= len(groups)
    found = paired_bootstrap(groups, np.random.default_rng(42), block=128)
    np.testing.assert_allclose(found['interval'], np.quantile(expected, [.025, .975]), atol=1e-14)
    assert found['estimate'] == pytest.approx(np.mean([x.mean() for x in groups]))
    assert agreement(found, {'estimate': found['estimate'], 'percentile_95': found['interval']}, expected_n=8) == {
        'estimate': True, 'interval_95': True, 'n': True}


def test_bonferroni_and_size_weighting():
    groups = [np.ones(3), np.full(7, 3.)]
    result = bonferroni(groups, 'size')
    assert result['draws'] == 30000
    assert result['estimate'] == pytest.approx(2.4)
    assert result['interval'] == pytest.approx([2.4, 2.4])


def write_window_fixture(path: Path):
    n = 32
    truth = np.arange(n, dtype=float) + 60
    censored = np.zeros(n, bool)
    defined = np.ones(n, bool)
    censored[0] = True
    truth[0] = 800
    defined[1] = False
    truth[1] = np.nan
    ids = np.arange(n)
    fit = np.full(n, 100.)
    large = np.stack([np.full(n, 80.), np.full(n, 100.), np.full(n, 120.)], axis=1)
    slope = np.full(n, 90.)
    counts = np.zeros((n, 20, 9, 4), dtype=np.uint16)
    counts[..., 0] = 1000
    data = {'case_id': ids, 'counts': counts, 'window': np.zeros((n, 20, 15), np.float32),
            'continuous': truth, 'continuous_defined': defined, 'continuous_censored': censored,
            'continuous_undefined': ~defined,
            'continuous_early': defined & ~censored & (truth <= 20),
            'window_fit': fit, 'large3200': large, 'physics_large': slope}
    archive = path/'seed_152641.npz'
    np.savez_compressed(archive, **data)
    manifest = {'phase': 'pilot', 'seeds': [152641], 'n_per_seed': n,
                'raw_sha256': {archive.name: file_hash(archive)}}
    (path/'manifest.json').write_text(json.dumps(manifest))
    mask = defined & ~censored
    y = truth[mask]
    loss = abs(fit[mask]-y)
    diff = loss - np.mean(abs(large[mask]-y[:, None]), axis=1)
    rng = np.random.default_rng(152659)
    indices = rng.integers(0, len(diff), size=(5000, len(diff)))
    paired = {'estimate': float(diff.mean()), 'percentile_95': np.quantile(diff[indices].mean(axis=1), [.025, .975]).tolist()}
    summary = {'targets': {'continuous': {'per_seed': {'152641': {'joint_n': int(mask.sum())}},
                                          'paired_window_fit_minus_large_mean_loss': paired}}}
    (path/'summary.json').write_text(json.dumps(summary))
    return data


def test_window_exclusions_and_individual_loss_not_ensemble(tmp_path):
    data = write_window_fixture(tmp_path)
    report = validate_window(tmp_path, allow_legacy_pilot=True)
    assert report['exclusions'] == [{'seed': 152641, 'censored': 1, 'undefined': 1, 'eligible': 30}]
    results = report['comparisons']
    assert all(results['mean_individual_loss']['agreement'].values())
    assert results['prediction_ensemble']['agreement']['status'] == 'not_recorded_in_saved_summary'
    assert results['mean_individual_loss']['estimate'] != pytest.approx(results['prediction_ensemble']['estimate'])
    data['case_id'][0] = 999
    np.savez_compressed(tmp_path/'seed_152641.npz', **data)
    with pytest.raises(ValueError, match='changed archive'):
        validate_window(tmp_path)
    manifest_path = tmp_path/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['raw_sha256']['seed_152641.npz'] = file_hash(tmp_path/'seed_152641.npz')
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='unpaired case ids'):
        validate_window(tmp_path)


def test_array_digest_covers_dtype_and_shape():
    x = np.arange(4, dtype=np.int16)
    assert array_hash(x) != array_hash(x.reshape(2, 2))
    assert array_hash(x) != array_hash(x.astype(np.int32))


def test_legacy_secondary_requires_explicit_pilot_opt_in(tmp_path):
    write_window_fixture(tmp_path)
    with pytest.raises(ValueError, match='saved contrast missing'):
        validate_window(tmp_path)
    assert validate_window(tmp_path, allow_legacy_pilot=True)['phase'] == 'pilot'


def test_missing_studies_give_nonzero_cli_and_report(tmp_path, monkeypatch):
    import sys
    from scripts.verify_dimer_evidence import main
    root = tmp_path/'root'
    root.mkdir()
    output = tmp_path/'report.json'
    monkeypatch.setattr(sys, 'argv', ['verify', '--root', str(root), '--phase', 'pilot', '--output', str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    report = json.loads(output.read_text())
    assert all(v['status'] == 'unavailable' for v in report['studies'].values())


def test_provenance_drift_keeps_numerical_report(tmp_path, monkeypatch):
    import scripts.verify_dimer_evidence as verifier
    for name in ('calibrated_pilot', 'probe_pilot', 'window_pilot'):
        (tmp_path/name).mkdir()
    good = {'phase': 'pilot', 'source_integrity': {'checked': 1, 'changed': [], 'missing': []}}
    drift = {'phase': 'pilot', 'source_integrity': {'checked': 1, 'changed': ['source.py'], 'missing': []},
             'comparisons': {'example': {'estimate': 2.}}}
    monkeypatch.setattr(verifier, 'validate_calibrated', lambda path: drift)
    monkeypatch.setattr(verifier, 'validate_probe', lambda path: good)
    monkeypatch.setattr(verifier, 'validate_window', lambda path, allow_legacy_pilot: good)
    report = verifier.verify(tmp_path, 'pilot')
    cal = report['studies']['calibrated']
    assert cal['status'] == 'drift' and cal['numerical_status'] == 'verified'
    assert cal['comparisons']['example']['estimate'] == 2.
