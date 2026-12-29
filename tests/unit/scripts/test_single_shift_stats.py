import hashlib

import numpy as np
import pytest

from scripts.single_shift_stats import MODES, SEEDS, analyze, load_case


def test_paired_contrasts_and_shapes():
    cases = []
    for mode in MODES:
        for seed in SEEDS:
            y = np.arange(120, dtype=float)
            record = {'mode': mode, 'seed': seed, 'truth': y, 'shape': np.arange(120) % 6}
            for channel in ('B', 'C'):
                record[channel] = {'bilstm': np.tile((y+2)[:, None], (1, 3)),
                                   'matched': y+1, 'alternate': y+1.5, 'changed_prior': y+3}
            cases.append(record)
    result = analyze(cases, draws=100)
    assert len(result['primary']) == 12
    assert result['primary']['slow_B_bilstm_minus_matched']['estimate'] == 1
    assert result['primary']['slow_B_bilstm_minus_matched']['ci95'] == pytest.approx([1, 1])
    assert result['primary']['nominal_C_bilstm_minus_changed_prior']['estimate'] == -1
    assert result['nominal_by_shape']['0']['B']['matched'] == {'n': 60, 'mae': 1}
    with pytest.raises(ValueError):
        analyze(cases[:-1], draws=2)


def test_mismatched_hash_or_ids_rejected(tmp_path):
    y = np.arange(120)
    source = tmp_path / 'nominal_20262101.npz'
    np.savez(source, truth=y, shape=y % 6, id=y, B=np.zeros((120, 3)), C=np.zeros((120, 3)))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = {'id': y, 'input_sha256': digest, **{k: y for k in ('B', 'C', 'alt_B', 'alt_C', 'corrected_B', 'corrected_C')}}
    target = tmp_path / 'll_nominal_20262101.npz'
    np.savez(target, **payload)
    assert load_case(tmp_path, 'nominal', 20262101)['B']['matched'].shape == (120,)
    payload['input_sha256'] = '0' * 64
    np.savez(target, **payload)
    with pytest.raises(ValueError, match='hash or IDs'):
        load_case(tmp_path, 'nominal', 20262101)
    payload['input_sha256'] = digest
    payload['id'] = y[::-1]
    np.savez(target, **payload)
    with pytest.raises(ValueError, match='hash or IDs'):
        load_case(tmp_path, 'nominal', 20262101)
