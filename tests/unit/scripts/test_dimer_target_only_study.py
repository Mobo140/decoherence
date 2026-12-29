from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dimer_target_only_study as study
from scripts.dimer_joint_budget import make_cases
from src.evaluation.dimer_recalibrated import lifetimes


def cases():
    value = make_cases(778, 1)
    value['truth'] = lifetimes(value['states'], value['J'], value['k'])
    return value


def mock_fit(name, counts):
    n = len(counts)
    return SimpleNamespace(J=np.full(n, .8), k=np.full(n, .5), time=np.full(n, 100.),
                           fallback=np.zeros(n, dtype=bool), loss=np.full(n, .01),
                           converged=np.ones(n, dtype=bool))


def test_exact_allocation_nesting_and_independent_streams():
    data = cases()
    count = study.draw_counts(data, 153401)
    again = study.draw_counts(data, 153401)
    other = study.draw_counts(data, 153402)
    for key in count:
        np.testing.assert_array_equal(count[key], again[key])
    assert np.any(count['counts_R20'] != other['counts_R20'])
    assert np.all(count['counts_R20'] <= count['counts_T20'][:, :7])
    assert np.all(count['counts_T20'][:, :7] <= count['counts_R160'])
    assert np.all(count['counts_R160'] <= count['counts_Known'])
    assert np.all(count['counts_R160'][:, [0, 2]] <= count['counts_T9'][:, :2])
    assert np.all(count['counts_T9'][:, :2] <= count['counts_Known'][:, [0, 2]])
    assert np.all(count['references_R160'][:, 0] <= count['references_R20'][:, 0])
    for method, total in [('R20', 25200+37800), ('T20', 63000), ('T9', 63000),
                          ('R160', 37800+25200), ('Known', 63000)]:
        n = count[f'counts_{method}'].sum(axis=(1, 2))
        if method in ('R20', 'R160'):
            n = n+count[f'references_{method}'].sum(axis=(1, 2))
        assert np.all(n == total)


def test_paired_prediction_mask_and_summary(monkeypatch):
    monkeypatch.setattr(study, 'target_predict', mock_fit)
    data = cases()
    counts = study.draw_counts(data, 153401)
    result = study.predictions(data, counts)
    data.update(counts)
    data.update(result)
    study.validate(data, 1)
    assert np.all(np.isnan(data['loss'][:, [0, 3, 4]]))
    assert np.all(np.isfinite(data['loss'][:, [1, 2]]))
    data['J_hat'][0, 1] = .4+5e-9
    data['J_hat'][1, 1] = .4+2e-8
    summary = study.summarize([(153401, data)], draws=100)
    assert summary['per_seed']['153401']['T20']['J_boundary'] == 1
    loss = abs(data['predictions']-data['truth'][:, None])
    np.testing.assert_allclose(summary['contrasts']['T20_minus_R20']['estimate'],
                               np.mean(loss[:, 1]-loss[:, 0]), rtol=0, atol=1e-12)
    assert summary['primary'] == 'T20_minus_R20'
    assert summary == study.summarize([(153401, data)], draws=100)
    broken = dict(data)
    broken['counts_T9'] = broken['counts_T9'].copy()
    broken['counts_T9'][0, 0] = [7000, 0, 0, 0]
    with pytest.raises(ValueError, match='not nested'):
        study.validate(broken, 1)


def test_target_fit_failure_is_diagnostic(monkeypatch):
    def bad(name, counts):
        result = mock_fit(name, counts)
        result.loss[0] = np.nan
        return result
    monkeypatch.setattr(study, 'target_predict', bad)
    data = cases()
    with pytest.raises(ValueError, match='nonfinite residual'):
        study.predictions(data, study.draw_counts(data, 153401))


def test_synthetic_archive_recompute_and_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'target_predict', mock_fit)
    monkeypatch.setitem(study.N_PER_BIN, 'pilot', 1)
    out = tmp_path/'synthetic'
    study.run('pilot', out)
    report = study.verify(out)
    second = tmp_path/'synthetic_again'
    study.run('pilot', second)
    assert study.sha(out/'seed_153401.npz') == study.sha(second/'seed_153401.npz')
    assert study.sha(out/'summary.json') == study.sha(second/'summary.json')
    assert report['primary'] == 'T20_minus_R20'
    assert report['bootstrap']['draws'] == 10000
    import json
    manifest_path = out/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['boundary_tolerance'] == 1e-8 and 'runtimes' not in manifest
    with np.load(out/'seed_153401.npz') as data:
        assert 'runtimes' not in data.files
    manifest['delay_max']['T20'] = 21
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='manifest specification'):
        study.verify(out)
    manifest['delay_max']['T20'] = 20
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(FileExistsError):
        study.run('pilot', out)
    with (out/'seed_153401.npz').open('ab') as stream:
        stream.write(b'tamper')
    with pytest.raises(ValueError, match='archive hash'):
        study.verify(out)
