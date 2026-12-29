import json
from pathlib import Path

import numpy as np
import pytest

from scripts import dimer_budget as experiment
from src.physics.dimer_modes import dimer_rates


def test_state_streams_and_control_are_disjoint():
    p = experiment.states_for(152601, 0, 0, 0, 5)
    np.testing.assert_array_equal(p, experiment.states_for(152601, 0, 0, 0, 5))
    assert not np.array_equal(p, experiment.states_for(152601, 0, 0, 1, 5))
    assert not np.array_equal(p, experiment.states_for(152602, 0, 0, 0, 5, training=True))
    mixed = experiment.states_for(152601, 1, 0, 0, 5)
    np.testing.assert_allclose(np.trace(mixed, axis1=-2, axis2=-1), 1, atol=1e-14)
    assert np.min(np.linalg.eigvalsh(mixed)) > 0
    assert np.max(np.abs(np.linalg.eigvalsh(p)[:, -1]-1)) < 1e-14


def test_fallback_is_explicit_and_does_not_exclude_states():
    rates = dimer_rates(.8, .1, .2, .5)
    coords = np.zeros((3, 12))
    coords[1, 0] = 1e-13
    coords[2, 0] = 1
    result, fallback = experiment.estimate_times(coords, rates, 123.)
    assert fallback.tolist() == [True, True, False]
    np.testing.assert_array_equal(result[:2], [123., 123.])
    assert result[2] == pytest.approx(1/rates.singlet_triplet)


def test_paired_states_independent_shots_and_exact_budget():
    control = {'median': np.full(18, 123.)}
    data, diag = experiment.create_seed(152601, 3, (6300, 63000), control)
    assert data['states'].shape == (54, 4, 4)
    np.testing.assert_array_equal(data['states'][:3], experiment.states_for(152601, 0, 0, 0, 3))
    for budget in (6300, 63000):
        for name in experiment.DESIGNS:
            counts = data[f'counts_b{budget}_{name}']
            assert counts.shape == (54, len(experiment.protocol_cells(name)), 4)
            np.testing.assert_array_equal(counts.sum(axis=-1), budget//counts.shape[1])
        for method in experiment.METHODS:
            assert np.isfinite(data[f'prediction_b{budget}_{method}']).all()
    # The same five-cell observations at two budgets are independently sampled.
    a = data['counts_b6300_five'].astype(float)/1260
    b = data['counts_b63000_five'].astype(float)/12600
    assert not np.array_equal(a, b)
    assert max(x['noiseless_abs_error_max'] for x in diag if x['protocol'] != 'three') < 1e-9
    assert max(x['noiseless_abs_error_max'] for x in diag if x['protocol'] == 'three' and x['ensemble'] == 'pure') < 1e-8
    assert max(x['noiseless_abs_error_max'] for x in diag if x['protocol'] == 'three' and x['ensemble'] == 'mixed') > 1


def test_noiseless_roundoff_is_clipped():
    class RoundedMeasurement:
        def probabilities(self, states):
            p = np.full((len(states), 3, 4), 1 / 3)
            p[..., 0] = -1e-16
            return p

    rates = dimer_rates(.8, .1, .2, .5)
    result, fallback = experiment.noiseless_estimate(
        'three', RoundedMeasurement(), np.zeros((2, 4, 4)), rates, 123.)
    assert np.isfinite(result).all()
    assert fallback.shape == (2,)


def test_parallel_counterexample():
    counterexample = experiment.alias_example()
    assert min(counterexample['minimum_eigenvalues']) > 0
    assert max(counterexample['max_parallel_joint_probability_differences']) < 1e-14
    assert abs(np.diff(counterexample['threshold_times'])[0]) > 1


def test_summary_recomputed_from_raw_and_existing_out_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, 'TRAIN_N', 4)
    out = tmp_path/'pilot'
    experiment.run('pilot', out)
    expected = json.loads((out/'summary.json').read_text())
    assert experiment.recompute(out) == expected
    with pytest.raises(FileExistsError):
        experiment.run('pilot', out)
    archive_path = out/'seed_152601.npz'
    original = archive_path.read_bytes()
    archive_path.write_bytes(original + b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        experiment.recompute(out)
    archive_path.write_bytes(original)
    with np.load(archive_path, allow_pickle=False) as archive:
        modified = {key: archive[key] for key in archive.files}
    modified['counts_b6300_five'][0, 0, 0] += 1
    np.savez_compressed(archive_path, **modified)
    manifest_path = out/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['raw_archive_sha256'][archive_path.name] = experiment.digest(archive_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='invalid counts'):
        experiment.recompute(out)
