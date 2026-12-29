import json
import numpy as np
import pytest
from scripts.render_preparation_readout import (BUDGETS, LEVELS, METHODS, _hash,
                                                _interval, analyze, render)


def fixture(folder):
    folder.mkdir()
    rng = np.random.default_rng(42)
    groups = np.repeat(np.array([(j,k) for j in range(3) for k in range(3)]), 4, axis=0)
    arrays = []
    hashes = {}
    np.savez(folder/'control.npz', x=np.array([1]))
    hashes['control.npz'] = _hash(folder/'control.npz')
    for seed in (1, 2):
        truth = rng.uniform(60, 120, (len(groups), 3))
        data = {'strata': groups, 'truth': truth}
        for budget in BUDGETS:
            for i, method in enumerate(METHODS):
                data[f'prediction_b{budget}_{method}'] = truth+rng.normal(0, i+1, truth.shape)
        path = folder/f'seed_{seed}.npz'; np.savez(path, **data)
        hashes[path.name] = _hash(path); arrays.append(data)
    summary = {'budgets': {}}
    for budget in BUDGETS:
        levels = {}
        for ei, level in enumerate(LEVELS):
            methods = {}
            for method in METHODS:
                errors = np.concatenate([abs(d[f'prediction_b{budget}_{method}'][:, ei]-d['truth'][:, ei]) for d in arrays])
                methods[method] = {'n': len(errors), 'mae':float(errors.mean())}
            levels[str(level)] = {'methods': methods}
        summary['budgets'][str(budget)] = {'levels': levels}
    (folder/'summary.json').write_text(json.dumps(summary))
    manifest = {'phase':'final', 'seeds':[1, 2], 'budgets':list(BUDGETS), 'levels':list(LEVELS),
                'J':[.4,.8,1.2], 'k':[0,.5,1.], 'n_per_stratum':4,
                'raw_sha256': hashes, 'summary_sha256':_hash(folder/'summary.json')}
    (folder/'manifest.json').write_text(json.dumps(manifest))


def test_paired_resampling_order_and_reproducibility():
    a = [np.array([1.,2.,3.]), np.array([4.,5.])]
    point, interval = _interval(a, 152819, 5000)
    shift, shifted = _interval([x+2 for x in a], 152819, 5000)
    assert shift == pytest.approx(point+2)
    np.testing.assert_allclose(shifted, interval+2)


def test_synthetic_bilingual_render_and_input_integrity(tmp_path):
    folder = tmp_path/'input'; fixture(folder)
    data = analyze(folder, draws=100)
    assert data['bootstrap_seed'] == 152819
    assert data['budgets']['6300']['0.1']['four']['n'] == 72
    out = tmp_path/'out'; render(folder, out, preview=True)
    for lang in ('en', 'ru'):
        for suffix in ('pdf', 'png'):
            assert (out/f'dimer_preparation_readout_{lang}.{suffix}').stat().st_size > 1000
    report = json.loads((out/'dimer_preparation_readout_intervals.json').read_text())
    assert report['resamples'] == 5000 and report['bootstrap_seed'] == 152819
    with pytest.raises(FileExistsError): render(folder, out)
    path = folder/'seed_1.npz'; path.write_bytes(path.read_bytes()+b'x')
    with pytest.raises(ValueError, match='raw hash'): analyze(folder, draws=100)
