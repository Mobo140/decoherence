import numpy as np
import pytest
from scripts.single_matched_stats import ARMS, analyze, metrics, load_cohort


def cases(tag):
    n = 12
    y = np.arange(n, dtype=float)+3
    d = {'cohort': tag, 'id': np.arange(n), 'shape': np.arange(n)%6, 'truth': y}
    for c in ('B', 'C'):
        d[c] = {}
        for a in ARMS:
            e = 2 if a == 'lstm_only' else 1
            if c == 'C' and a == 'physics_feature':
                e = 1.5
            val = y+e
            d[c][a] = np.repeat(val[:,None],3,axis=1) if a in ('lstm_only','physics_feature','physics_lstm') else val
    return d


def test_paired_contrasts_and_identity():
    r = analyze([cases(1), cases(2), cases(3)], draws=1000)
    x = r['contrasts']['interaction']
    assert x['estimate'] == pytest.approx(-.5)
    assert x['ci95'] == pytest.approx([-.5, -.5])
    assert x['ci_bonferroni_98_333'] == pytest.approx([-.5, -.5])
    assert r['metrics']['B']['physics_feature']['mae'] == 1
    assert metrics([1, 2], [2, 1])['c3'] == 2


def test_rejects_bad_ids_or_nonfinite():
    d=cases(1)
    d['id'][0] = d['id'][1]
    with pytest.raises(ValueError):
        analyze([d], draws=2)
    d=cases(1)
    d['B']['slope'][0] = np.nan
    with pytest.raises(ValueError):
        analyze([d], draws=2)


def test_mismatched_labels_rejected(tmp_path):
    ids=np.arange(200)
    np.savez(tmp_path/'test_1.npz',trajectory_id=ids,crossing=ids,shape_index=ids%6,counts_B=ids,counts_C=ids,times=np.full(200,2),censored=np.zeros(200))
    np.savez(tmp_path/'predictions_B_1.npz',trajectory_id=ids,crossing=ids+1)
    with pytest.raises(ValueError, match='labels'):
        load_cohort(tmp_path, 1)


def test_likelihood_different_cohort_counts_rejected(tmp_path):
    import hashlib
    ids = np.arange(200)
    counts = np.arange(1200).reshape(200, 2, 3)
    digest = hashlib.sha256(np.ascontiguousarray(counts).tobytes()).hexdigest()
    np.savez(tmp_path / 'test_1.npz', trajectory_id=ids, crossing=ids,
             shape_index=ids % 6, counts_B=counts, counts_C=counts,
             times=np.full(200, 2), censored=np.zeros(200))
    for channel in ('B', 'C'):
        np.savez(tmp_path / f'predictions_{channel}_1.npz', trajectory_id=ids,
                 crossing=ids, physics=ids, lstm_only=np.zeros((200, 3)),
                 physics_feature=np.zeros((200, 3)), physics_lstm=np.zeros((200, 3)))
    values = dict(trajectory_id=ids, cohort_seed=1, counts_B_sha256=digest,
                  counts_C_sha256='0' * 64, likelihood_B=ids, likelihood_C=ids,
                  likelihood_B_alt=ids, likelihood_C_alt=ids)
    np.savez(tmp_path / 'likelihood_1.npz', **values)
    with pytest.raises(ValueError, match='counts digest'):
        load_cohort(tmp_path, 1)
    values['counts_C_sha256'] = digest
    values['cohort_seed'] = 2
    np.savez(tmp_path / 'likelihood_1.npz', **values)
    with pytest.raises(ValueError, match='cohort seed'):
        load_cohort(tmp_path, 1)
    values['cohort_seed'] = 1
    np.savez(tmp_path / 'likelihood_1.npz', **values)
    assert load_cohort(tmp_path, 1)['cohort'] == 1
