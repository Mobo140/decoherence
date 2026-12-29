import json

import numpy as np
import pytest

from scripts import dimer_tilt_control as control
from src.evaluation.dimer_generator import infer_generator, reference_probabilities
from src.evaluation.dimer_recalibrated import lifetimes
from src.evaluation.dimer_tilted import probabilities


def source_metadata():
    return {'budgets': [6300, 63000], 'g': .1, 'theta': .2, 'reference_first_delay': .5,
            'clock_intensity': 1, 'cases': 'continuous stratified',
            'counts_outcome_order': ['++', '+-', '-+', '--'],
            'allocation_and_shots_time': {'63000': {'overall': {'five': {
                'target_per_cell': 7560, 'reference_01': 2520, 'reference_00': 22680, 'total': 63000}}}}}


def cases():
    strata = np.array([(j, k) for j in range(3) for k in range(3)])
    j = .4+.8*(strata[:, 0]+.5)/3
    k = (strata[:, 1]+.5)/3
    rng = np.random.default_rng(99)
    x = rng.normal(size=(9, 4, 4))+1j*rng.normal(size=(9, 4, 4))
    rho = x @ x.swapaxes(-1, -2).conj()
    rho /= np.trace(rho, axis1=-2, axis2=-1)[:, None, None]
    target_p = probabilities(rho, j, k, False)
    target = np.array([[rng.multinomial(7560, p) for p in row] for row in target_p], dtype=np.uint32)
    ref_p = reference_probabilities(j, k, 160)
    refs = np.array([[rng.multinomial(shots, p) for p, shots in zip(row, (2520, 22680))]
                     for row in ref_p], dtype=np.uint32)
    fit = infer_generator(refs, 160)
    return {'J': j, 'k': k, 'states': rho, 'truth': lifetimes(rho, j, k), 'strata': strata,
            'b63000_overall_J_hat': fit.J, 'b63000_overall_k_hat': fit.k,
            'state_index': np.zeros(9, dtype=int), 'b63000_target_reduced5': target,
            'b63000_overall_references': refs}


def test_shared_cells_paired_counts_and_reproducibility():
    data = cases()
    first = control.process(data, 153131, n_per_bin=1)
    second = control.process(data, 153131, n_per_bin=1)
    other = control.process(data, 153132, n_per_bin=1)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert np.all(first['wv_counts'].sum(axis=-1) == 7560)
    assert np.any(first['wv_counts'] != other['wv_counts'])
    counts = data['b63000_target_reduced5'].copy()
    counts[:, 3] = first['wv_counts']
    np.testing.assert_array_equal(counts[:, [0, 1, 2, 4]], data['b63000_target_reduced5'][:, [0, 1, 2, 4]])
    assert first['predictions'].shape == first['fallback'].shape == (9, 6)
    assert first['fallback'].dtype == np.bool_
    assert not {'states', 'truth', 'J', 'k'} & first.keys()


def test_paired_summary_and_noiseless_scope():
    data = cases()
    result = control.process(data, 153131, n_per_bin=1)
    summary = control.paired_summary([(data, result)], draws=100)
    pred, truth = result['predictions'], data['truth']
    expected = np.mean(abs(pred[:, 1]-truth)-abs(pred[:, 0]-truth))
    np.testing.assert_allclose(summary['paired_wv_minus_uv']['known']['wv_minus_uv_mae'], expected)
    assert 'outside shot budgets' in summary['noiseless_diagnostic']
    assert not summary['methods']['uv_noiseless_estimated']['finite_shot_target']
    assert not summary['methods']['wv_noiseless_estimated']['finite_shot_target']
    assert summary == control.paired_summary([(data, result)], draws=100)
    assert summary['bootstrap']['interpretation'].startswith('descriptive')


def test_fixed_counterexample():
    result = control.witness()['predictions']
    assert abs(result['UV'][0]-result['UV'][1]) < 1e-9
    assert abs(result['WV'][0]-result['WV'][1]) > 1e-9


def test_invalid_counts_and_source_hash(tmp_path):
    data = cases()
    data['b63000_overall_references'][0, 0, 0] += 1
    with pytest.raises(ValueError, match='counts'):
        control.process(data, 153131, n_per_bin=1)
    hashes = {}
    for seed in control.SEEDS:
        path = tmp_path/f'seed_{seed}.npz'
        path.write_bytes(b'archive')
        hashes[path.name] = control.sha(path)
    (tmp_path/'summary.json').write_text('{}')
    manifest = {'phase': 'final', 'seeds': list(control.SEEDS), 'n_per_stratum_seed': 96,
                'plan': {'overall': {'fraction': .4, 'ratio': .1, 'delay': 160}},
                'raw_sha256': hashes, 'summary_sha256': control.sha(tmp_path/'summary.json'),
                **source_metadata()}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    control.source_manifest(tmp_path)
    (tmp_path/f'seed_{control.SEEDS[0]}.npz').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        control.source_manifest(tmp_path)


def test_synthetic_roundtrip_verify_and_tampering(tmp_path, monkeypatch):
    source = tmp_path/'source'
    source.mkdir()
    hashes = {}
    for seed in control.SEEDS:
        name = f'seed_{seed}.npz'
        np.savez_compressed(source/name, **cases())
        hashes[name] = control.sha(source/name)
    (source/'summary.json').write_text('{}')
    manifest = {'phase': 'final', 'seeds': list(control.SEEDS), 'n_per_stratum_seed': 96,
                'plan': {'overall': {'fraction': .4, 'ratio': .1, 'delay': 160}},
                'raw_sha256': hashes, 'summary_sha256': control.sha(source/'summary.json'),
                **source_metadata()}
    (source/'manifest.json').write_text(json.dumps(manifest))
    original_validate = control.validate_cases
    original_process = control.process
    monkeypatch.setattr(control, 'validate_cases', lambda data, n: original_validate(data, 1))
    monkeypatch.setattr(control, 'process', lambda data, seed: original_process(data, seed, 1))
    out = tmp_path/'out'
    control.run(source, out)
    result = control.verify(out, source)
    assert result['cases'] == 27
    saved_manifest = json.loads((out/'manifest.json').read_text())
    assert saved_manifest['source_id'] == 'joint_final' and 'source' not in saved_manifest
    saved_manifest['code_sha256']['../../private'] = 'fake'
    (out/'manifest.json').write_text(json.dumps(saved_manifest))
    with pytest.raises(ValueError, match='invalid code hash identifiers'):
        control.verify(out, source)
    del saved_manifest['code_sha256']['../../private']
    saved_manifest['budget'] = 1
    (out/'manifest.json').write_text(json.dumps(saved_manifest))
    with pytest.raises(ValueError, match='invalid manifest specifications'):
        control.verify(out, source)
    saved_manifest['budget'] = 63000
    (out/'manifest.json').write_text(json.dumps(saved_manifest))
    with pytest.raises(ValueError, match='already exists'):
        control.run(source, out)
    with (out/f'seed_{control.SEEDS[0]}.npz').open('ab') as stream:
        stream.write(b'tamper')
    with pytest.raises(ValueError, match='output hash mismatch'):
        control.verify(out, source)
