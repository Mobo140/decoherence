import numpy as np
import pytest

from scripts import verify_shared_budget as audit
from src.evaluation.dimer_generator import infer_generator
from src.evaluation.dimer_recalibrated import predict


def test_block_ids_reject_duplicate_states():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 4, 4, 4)) + 1j*rng.normal(size=(2, 4, 4, 4))
    ids, blocks = audit.block_ids(x)
    assert len(ids) == 8 and len(blocks) == 2
    x[1, 0] = x[0, 0]
    with pytest.raises(ValueError, match='duplicate'):
        audit.block_ids(x)


def test_shared_reference_and_individual_targets():
    refs = np.array([[[55, 140, 105, 50], [125, 45, 50, 130]]], dtype=int)
    estimate = infer_generator(refs, 80)
    targets = np.tile(np.array([[[[10, 20, 30, 40]]*7]]), (1, 4, 1, 1))
    targets[0, 1, :, :] = [20, 10, 35, 35]
    J = np.broadcast_to(estimate.J[:, None], (1, 4))
    k = np.broadcast_to(estimate.k[:, None], (1, 4))
    result = predict('seven', targets.reshape(-1, 7, 4), J.ravel(), k.ravel())
    forecast = {'p': result.time.reshape(1, 4), 'p_fallback': result.fallback.reshape(1, 4)}
    audit.checked_forecast(forecast, 'p', targets, J, k, slow=True)
    wrong = targets.copy()
    wrong[0, [0, 1]] = wrong[0, [1, 0]]
    with pytest.raises(ValueError, match='p'):
        audit.checked_forecast(forecast, 'p', wrong, J, k)



def test_block_bootstrap_uses_common_indices():
    x = np.arange(6, dtype=float)
    group = np.column_stack((x, 2*x, x+5))
    result = audit.paired_block_bootstrap([group], draws=300, seed=2)
    np.testing.assert_allclose(result[:, 1], 2*result[:, 0])
    np.testing.assert_allclose(result[:, 2], result[:, 0]+5)
    np.testing.assert_array_equal(result, audit.paired_block_bootstrap([group], draws=300, seed=2))
    with pytest.raises(ValueError):
        audit.paired_block_bootstrap([])


def test_source_list_rejects_unsafe_names():
    with pytest.raises(ValueError, match='source'):
        audit.source_status({'../escape': 'bad'}, 'bad', ('scripts/safe.py',))


def test_small_synthetic_seed_replay_and_bootstrap():
    from scripts import dimer_shared_budget as runner

    data = runner.generate_seed(19876, 1)
    audit.verify_cases(data, 19876, 1)
    audit.verify_counts_and_predictions(data, 19876)
    summary = runner.summarize({19876: data})
    audit.verify_summary({19876: data}, summary)
    summary['contrasts']['drift']['S_minus_L']['ci95'][0] += 1
    with pytest.raises(ValueError, match='contrast'):
        audit.verify_summary({19876: data}, summary)
    altered = dict(data)
    altered['target_base'] = data['target_base'].copy()
    altered['target_base'][1, 0, [0, 1]] = altered['target_base'][1, 0, [1, 0]]
    with pytest.raises(ValueError, match='member/scenario stream'):
        audit.verify_counts_and_predictions(altered, 19876)


def test_small_synthetic_manifest_and_hash_guard(tmp_path, monkeypatch):
    import hashlib
    import inspect
    import json
    from scripts import dimer_shared_budget as runner

    seed = 19877
    monkeypatch.setitem(audit.SEEDS, 'pilot', (seed,))
    monkeypatch.setitem(audit.PER_BIN, 'pilot', 1)
    data = runner.generate_seed(seed, 1)
    path = tmp_path / f'seed_{seed}.npz'
    np.savez_compressed(path, **data)
    summary_path = tmp_path / 'summary.json'
    summary_path.write_text(json.dumps(runner.summarize({seed: data})))
    manifest = {
        'phase': 'pilot', 'seeds': [seed], 'blocks_per_stratum_seed': 1,
        'scenario_order': ['stable', 'drift'], 'method_order': ['L', 'P', 'S'],
        'members_per_block': 4, 'budget_per_target': 63000, 'budget_per_block': 252000,
        'delay': 160, 'reference_delay_first': .5, 'g': .1, 'theta': .2,
        'reference_subset_per_state': [1575, 14175], 'reference_extra_per_state': [945, 8505],
        'target_base_per_cell': 5400, 'target_extra_per_cell': 1350,
        'block_shots': {'L_and_P_reference': 100800, 'L_and_P_target': 151200,
                        'S_reference': 63000, 'S_target': 189000},
        'shot_time_per_block': {'L': 14520240, 'P': 14520240, 'S': 9075150},
        'drift': {'formula': 'k_i=k+0.08*v_i*k*(1-k)', 'v': [-1., -1/3, 1/3, 1.]},
        'count_order': ['++', '+-', '-+', '--'], 'raw_sha256': {path.name: audit.sha(path)},
        'summary_sha256': audit.sha(summary_path),
        'source_sha256': {name: audit.sha(audit.ROOT/name) for name in audit.SOURCES},
        'bath_rate_source_sha256': hashlib.sha256(inspect.getsource(audit.bath_rate).encode()).hexdigest(),
    }
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    result = audit.verify_phase(tmp_path, 'pilot', set(), set())
    assert result['blocks'] == 9
    assert result['sources'] == {'changed': [], 'missing': [], 'bath_rate_changed': False}
    manifest['block_shots']['S_target'] += 1
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='block_shots'):
        audit.verify_phase(tmp_path, 'pilot', set(), set())
    manifest['block_shots']['S_target'] -= 1
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    summary_path.write_text('{}')
    with pytest.raises(ValueError, match='summary hash'):
        audit.verify_phase(tmp_path, 'pilot', set(), set())
