import hashlib
import json
import numpy as np
import pytest
from scripts.render_dimer_assumptions import ARMS, _bootstrap, prepare, render


def fixture(folder):
    folder.mkdir()
    rng = np.random.default_rng(42)
    cohorts, hashes = [], {}
    for seed in (1, 2):
        truth = rng.uniform(30, 200, (10, 3))
        fit = truth+rng.normal(0, 5, (10, 3))
        slope = truth+rng.normal(0, 15, (10, 3))
        transformer = truth[..., None]+rng.normal(0, 10, (10, 3, 3))
        path = folder/f'seed_{seed}.npz'
        np.savez(path, continuous=truth, continuous_defined=np.ones((10, 3), bool),
                 continuous_censored=np.zeros((10, 3), bool), window_fit=fit,
                 physics_large=slope, large3200=transformer)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        cohorts.append((abs(fit-truth), abs(transformer-truth[..., None]).mean(axis=-1), abs(slope-truth)))
    (folder/'manifest.json').write_text(json.dumps({'arms': list(ARMS), 'seeds': [1, 2],
        'bootstrap_seed': 152739, 'bootstrap_resamples': 5000, 'raw_sha256': hashes}))
    aggregate, contrasts = {}, {}
    for i, arm in enumerate(ARMS):
        aggregate[arm] = {name: {'mae': float(np.mean([x[m][:, i].mean() for x in cohorts]))}
                          for m, name in enumerate(('window_fit', 'large3200_mean_individual', 'physics_large'))}
        point, ci = _bootstrap([x[0][:, i]-x[1][:, i] for x in cohorts], 152739, 5000)
        contrasts[arm] = {'mean_individual_loss': {'estimate': point, 'percentile_95': ci.tolist()}}
    (folder/'summary.json').write_text(json.dumps({'aggregate': {'arms': aggregate},
                                                   'within_arm_fit_contrasts': contrasts}))


def test_prepare_and_bilingual_render(tmp_path):
    folder = tmp_path/'input'; fixture(folder)
    data = prepare(folder)
    assert data['mae'].shape == (3, 3) and len(data['intervals']) == 3
    out = tmp_path/'out'; render(folder, out, preview=True)
    for language in ('en', 'ru'):
        for suffix in ('pdf', 'png'):
            assert (out/f'dimer_assumptions_{language}.{suffix}').stat().st_size > 1000
    with pytest.raises(FileExistsError):
        render(folder, out)


def test_rejects_modified_raw_and_summary(tmp_path):
    folder = tmp_path/'input'; fixture(folder)
    summary_path = folder/'summary.json'
    s = json.loads(summary_path.read_text())
    s['within_arm_fit_contrasts']['nominal']['mean_individual_loss']['estimate'] += 1
    summary_path.write_text(json.dumps(s))
    with pytest.raises(ValueError, match='paired interval'):
        prepare(folder)
    fixture_path = folder/'seed_1.npz'
    fixture_path.write_bytes(fixture_path.read_bytes()+b'x')
    with pytest.raises(ValueError, match='raw hash'):
        prepare(folder)
