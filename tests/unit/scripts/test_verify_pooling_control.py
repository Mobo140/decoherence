from itertools import combinations

import numpy as np
import pytest

from scripts import verify_pooling_control as audit


def test_exact_conditional_p_superuniform_including_ties():
    pvalues = []
    for positions in combinations(range(8), 4):
        x = np.bincount(np.array(positions)//2, minlength=4)
        pvalues.append(audit.exact_small_p(x))
    pvalues = np.array(pvalues)
    for alpha in np.unique(pvalues):
        assert np.mean(pvalues <= alpha) <= alpha+1e-14
    assert audit.exact_small_p(np.ones(4, dtype=int)) == 1
    assert audit.exact_small_p(np.array([2, 2, 0, 0])) == pytest.approx(6/70)
    with pytest.raises(ValueError):
        audit.exact_small_p(np.array([3, 0, 0, 0]))


def test_randomization_matches_engine_and_depends_only_on_margins():
    from src.evaluation.dimer_pooling import pooling_test, test_statistic as engine_statistic

    for positions in combinations(range(8), 4):
        x = np.bincount(np.array(positions)//2, minlength=4)
        assert int(engine_statistic(x, 2-x)) == 4*int(np.sum((4*x-4)**2))
    table = np.array([[1, 0, 0, 1], [2, 0, 0, 0],
                      [1, 0, 0, 1], [0, 0, 0, 2]], dtype=int)
    for seed in range(5):
        expect = pooling_test(table, np.random.default_rng(seed))
        observed = audit.conditional_test(table, np.random.default_rng(seed))
        assert observed == (expect.statistic, expect.exceed, expect.p_value, expect.choose_pool)
    # The upper tail includes all ties; the +1 correction makes p positive.
    constant = np.array([[0, 1, 1, 0]]*4)
    assert audit.conditional_test(constant, np.random.default_rng(42)) == (0, 999, 1., True)


def test_small_synthetic_replay_and_tampering():
    from scripts import dimer_pooling_control as runner
    from scripts.verify_shared_budget import verify_cases

    data = runner.generate_seed(19876, 1)
    verify_cases(data, 19876, 1)
    audit.verify_counts_and_predictions(data, 19876)
    summary = runner.summarize({19876: data})
    audit.verify_summary({19876: data}, summary)
    altered = dict(data)
    altered['choose_L'] = data['choose_L'].copy()
    altered['choose_L'][0, 0] = ~altered['choose_L'][0, 0]
    with pytest.raises(ValueError, match='conditional choice'):
        audit.verify_counts_and_predictions(altered, 19876)
    altered = dict(data)
    altered['target_counts'] = data['target_counts'].copy()
    altered['target_counts'][1, 0, [0, 1]] = altered['target_counts'][1, 0, [1, 0]]
    with pytest.raises(ValueError, match='target stream'):
        audit.verify_counts_and_predictions(altered, 19876)
    summary['contrasts']['drift']['H_minus_L']['ci95'][0] += 1
    with pytest.raises(ValueError, match='contrast'):
        audit.verify_summary({19876: data}, summary)


def test_small_synthetic_manifest_and_integrity(tmp_path, monkeypatch):
    from scripts import dimer_pooling_control as runner

    seed = 19877
    monkeypatch.setitem(audit.SEEDS, 'pilot', (seed,))
    monkeypatch.setitem(audit.PER_BIN, 'pilot', 1)
    monkeypatch.setitem(runner.SEEDS, 'pilot', (seed,))
    monkeypatch.setitem(runner.N_PER_BIN, 'pilot', 1)
    root = tmp_path/'pilot'
    runner.run('pilot', root)
    result = audit.verify_phase(root, 'pilot', set(), set())
    assert result['blocks'] == 9
    assert result['sources'] == {'changed': [], 'missing': [], 'bath_rate_changed': False}
    (root/'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='summary hash'):
        audit.verify_phase(root, 'pilot', set(), set())
