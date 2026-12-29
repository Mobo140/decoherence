import json
from pathlib import Path

import numpy as np
import pytest
from scripts.render_dimer_calibration import (_interval, calibration_data, digest,
                                               preparation_data, render)


def write_json(path, value):
    path.write_text(json.dumps(value))


def fixture(root):
    rng = np.random.default_rng(42)
    train, final, prep = [root/name for name in ('calibration_training', 'calibration', 'preparation_final')]
    for folder in (train, final, prep): folder.mkdir(parents=True)
    model = {'knots': [0,.05,.1,.162,.25,.4,.6,.8,1],
             'calibrator': {'coefficients': [0,.01,.02,0,-.01,-.02,0,.01,0]}}
    write_json(train/'model.json', model)
    write_json(train/'manifest.json', {'model_sha256': digest(train/'model.json')})
    write_json(final/'model.json', model)
    hashes, arrays = {}, []
    for seed in (1, 2):
        truth = rng.uniform(30, 200, 8)
        d = {'truth': truth, 'defined': np.ones(8, bool), 'censored': np.zeros(8, bool)}
        for name in ('piecewise', 'prior', 'raw', 'median_shift'):
            d[f'pred_{name}'] = truth+rng.normal(0, 5, 8)
        p = final/f'seed_{seed}.npz'; np.savez(p, **d); hashes[p.name] = digest(p); arrays.append(d)
    paired = {}
    for base in ('prior', 'raw', 'median_shift'):
        strata = [abs(d['pred_piecewise']-d['truth'])-abs(d[f'pred_{base}']-d['truth']) for d in arrays]
        point, ci = _interval(strata, 152759, 5000)
        paired[f'piecewise_minus_{base}'] = {'estimate': point, 'interval': ci.tolist(), 'n': 16}
    write_json(final/'summary.json', {'paired': paired})
    write_json(final/'manifest.json', {'seeds':[1, 2], 'rows_sha256':hashes,
        'summary_sha256':digest(final/'summary.json'), 'model_sha256':digest(final/'model.json'),
        'frozen_training_model_sha256':digest(train/'model.json'),
        'frozen_training_manifest_sha256':digest(train/'manifest.json'),
        'bootstrap_seed':152759, 'bootstrap_resamples':5000})
    hashes, losses = {}, []
    for seed in (1, 2):
        truth = rng.uniform(30, 200, (8, 2))
        d = {'continuous':truth, 'continuous_defined':np.ones((8, 2), bool),
             'continuous_censored':np.zeros((8, 2), bool),
             'window_fit':truth+rng.normal(0, 5, (8, 2)),
             'prep_capped':truth+rng.normal(0, 5, (8, 2)),
             'large3200':truth[..., None]+rng.normal(0, 10, (8, 2, 3))}
        p = prep/f'seed_{seed}.npz'; np.savez(p, **d); hashes[p.name] = digest(p)
        losses.append((abs(d['window_fit']-truth), abs(d['prep_capped']-truth),
                       np.mean(abs(d['large3200']-truth[...,None]), axis=-1)))
    paired, aggregate = {}, {}
    for i, arm in enumerate(('nominal', 'impure')):
        aggregate[arm] = {name:{'n':16,'mae':float(np.mean([x[m][:,i].mean() for x in losses]))}
                          for m, name in enumerate(('pure','nuisance','network_individual_mean'))}
        for m, name in ((0,'pure'), (2,'network_individual_mean')):
            strata = [x[1][:,i]-x[m][:,i] for x in losses]
            point, ci = _interval(strata, 152779, 5000)
            paired[f'{arm}/nuisance_minus_{name}'] = {'estimate':point,'interval':ci.tolist(),'n':16}
    write_json(prep/'summary.json', {'paired':paired, 'aggregate':aggregate})
    write_json(prep/'manifest.json', {'seeds':[1, 2], 'raw_sha256':hashes,
        'summary_sha256':digest(prep/'summary.json'), 'bootstrap_seed':152779, 'bootstrap_resamples':5000})


def test_data_and_bilingual_exports(tmp_path):
    root = tmp_path/'root'; root.mkdir(); fixture(root)
    assert len(calibration_data(root)['intervals']) == 3
    assert preparation_data(root)['means'].shape == (3, 2)
    out = tmp_path/'figures'; render(root, out, preview=True)
    for fig in ('calibration', 'preparation'):
        for language in ('en', 'ru'):
            for ext in ('pdf', 'png'):
                assert (out/f'dimer_{fig}_{language}.{ext}').stat().st_size > 1000
    with pytest.raises(FileExistsError): render(root, out)


def test_rejects_modified_summary_and_raw(tmp_path):
    root = tmp_path/'root'; root.mkdir(); fixture(root)
    path = root/'calibration'/'seed_1.npz'; path.write_bytes(path.read_bytes()+b'x')
    with pytest.raises(ValueError, match='raw hash'): calibration_data(root)
    path = root/'preparation_final'/'summary.json'; path.write_text('{}')
    with pytest.raises(ValueError, match='summary hash'): preparation_data(root)
