#!/usr/bin/env python3
"""Independent read-only verification of the matched dimer assumption study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import j0

from scripts.verify_dimer_evidence import (agreement, checked_file_hashes, file_hash,
    load_npz, paired_bootstrap, provenance_hashes, read_json, require)

REPO = Path(__file__).resolve().parents[1]
ARMS = ('nominal', 'impure', 'dephasing')
FEATURES = tuple([f'sigma_{a}1' for a in 'xyz'] + [f'sigma_{a}2' for a in 'xyz']
                 + [f'corr_{a}{b}' for a in 'xyz' for b in 'xyz'])
BASE_METHODS = ('window_fit', 'window_fit_raw', 'physics_large', 'median_large')
REFERENCES = {'mean_individual_loss': 'large3200_mean_individual_loss',
              'prediction_ensemble': 'large3200_prediction_ensemble',
              'original_slope': 'physics_large'}


def features_from_counts(counts: np.ndarray) -> np.ndarray:
    """Independently recover ordered parallel marginals and nine parities."""
    require(counts.ndim == 5 and counts.shape[1:] == (3,20,9,4)
            and np.issubdtype(counts.dtype,np.integer) and np.all(counts >= 0)
            and np.all(counts.sum(axis=-1) == 1000), 'invalid raw counts')
    a, b = np.array([1,1,-1,-1]), np.array([1,-1,1,-1])
    one = np.stack([counts[..., i*3+i, :] @ a / 1000 for i in range(3)],axis=-1)
    two = np.stack([counts[..., i*3+i, :] @ b / 1000 for i in range(3)],axis=-1)
    corr = counts @ (a*b) / 1000
    return np.concatenate((one,two,corr),axis=-1).astype(np.float32)


def check_rows(d: dict, n: int, settings: dict) -> np.ndarray:
    """Validate every row, targets, timing, caps, fallback and paired mask."""
    require(np.array_equal(d['case_id'],np.arange(n)) and d['parameters'].shape == (n,5), 'unpaired IDs or parameter shape')
    p = d['parameters']
    require(np.isfinite(p).all() and np.all((p[:,0]>=.4)&(p[:,0]<=1.2))
            and np.all((p[:,1]>=0)&(p[:,1]<=2*np.pi))
            and np.allclose(p[:,2],j0(p[:,1])**2,atol=1e-12,rtol=0)
            and np.all((p[:,3]>=0)&(p[:,3]<=.3)) and np.all((p[:,4]>=.5)&(p[:,4]<=2)), 'invalid parameter draws')
    reconstructed = features_from_counts(d['counts'])
    require(d['window'].shape == (n,3,20,15) and d['window'].dtype == np.float32
            and np.array_equal(reconstructed,d['window']), 'features differ from raw counts')
    shape = (n,3)
    flags = ('continuous_censored','continuous_defined','continuous_undefined','continuous_early',
             'grid_censored','grid_early','low_initial_coherence','fit_success','fit_fallback')
    for key in flags:
        require(d[key].shape == shape and d[key].dtype == bool, f'invalid flag {key}')
    defined, censored, truth = d['continuous_defined'],d['continuous_censored'],d['continuous']
    require(truth.shape == shape and not np.any(censored & ~defined)
            and np.isfinite(truth[defined]).all() and np.isnan(truth[~defined]).all()
            and np.all((truth[defined] >= 0)&(truth[defined] <= 800)) and np.all(truth[censored] == 800)
            and np.array_equal(d['continuous_undefined'], ~defined)
            and np.array_equal(d['continuous_early'], defined & ~censored & (truth <= 20)), 'invalid continuous labels/flags')
    grid = d['grid']
    require(grid.shape == shape and np.isfinite(grid).all() and np.all((grid>=0)&(grid<=800))
            and np.all(grid[d['grid_censored']] == 800)
            and np.array_equal(d['grid_early'],~d['grid_censored'] & (grid<=20)), 'invalid grid labels/flags')
    initial, exposure = d['initial_coherence'], d['threshold_exposure']
    require(initial.shape == shape and np.isfinite(initial).all() and np.all(initial>=0)
            and np.array_equal(d['low_initial_coherence'],initial<=1e-10)
            and exposure.shape == shape, 'invalid coherence/exposure diagnostics')
    # Dephasing uses two clocks: no W(T) is defined when censored.
    exposure_needed = defined.copy()
    exposure_needed[:,2] &= ~censored[:,2]
    require(np.isfinite(exposure[exposure_needed]).all() and np.all(exposure[exposure_needed] > 0)
            and np.isnan(exposure[~exposure_needed]).all(), 'invalid exposure feasibility')
    require(np.array_equal(defined[:,0],defined[:,1]) and np.array_equal(censored[:,0],censored[:,1])
            and np.allclose(truth[:,0],truth[:,1],rtol=0,atol=1e-8,equal_nan=True), 'nominal/impure label mismatch')
    success, fallback = d['fit_success'], d['fit_fallback']
    require(np.array_equal(fallback,~success) and d['fit_status'].shape == shape
            and d['fit_status'].dtype.kind == 'U' and np.all(d['fit_status'] != '')
            and np.array_equal(d['fit_status'] == 'converged', success), 'invalid fit status/fallback')
    for name in ('fit_J','fit_k','fit_raw','fit_objective','fit_signal_strength','fit_seconds','fit_iterations','fit_retries'):
        require(d[name].shape == shape, f'invalid fit field {name}')
    require(np.isfinite(d['fit_seconds']).all() and np.all(d['fit_seconds'] >= 0)
            and np.issubdtype(d['fit_iterations'].dtype,np.integer)
            and np.issubdtype(d['fit_retries'].dtype,np.integer)
            and np.all(d['fit_iterations'] >= 0) and np.all((d['fit_retries'] >= 0)&(d['fit_retries'] <= 1)),
            'invalid fit timing/iterations')
    require(np.isfinite(d['fit_raw'][success]).all() and np.all(d['fit_raw'][success]>0)
            and np.isfinite(d['fit_J'][success]).all() and np.all((d['fit_J'][success]>=.4)&(d['fit_J'][success]<=1.2))
            and np.isfinite(d['fit_k'][success]).all() and np.all((d['fit_k'][success]>=0)&(d['fit_k'][success]<=1))
            and np.isfinite(d['fit_objective'][success]).all()
            and np.isfinite(d['fit_signal_strength'][success]).all(), 'invalid successful fit parameters')
    for name in BASE_METHODS:
        require(d[name].shape == shape and np.isfinite(d[name]).all(), f'invalid forecast {name}')
    large = settings['large3200']
    expected_raw = np.where(success,d['fit_raw'],large['median'])
    require(np.allclose(d['window_fit_raw'],expected_raw,rtol=0,atol=1e-10)
            and np.allclose(d['window_fit'],np.clip(expected_raw,20,large['cap']),rtol=0,atol=1e-10)
            and np.allclose(d['median_large'],np.clip(large['median'],20,large['cap']),rtol=0,atol=1e-10), 'fit fallback/cap mismatch')
    for name in ('window_fit','physics_large','median_large'):
        require(np.all((d[name]>=20)&(d[name]<=large['cap'])), f'{name} outside cap')
    for name in ('large3200','control480'):
        pred = d[name]
        require(pred.shape == (n,3,3) and np.isfinite(pred).all()
                and np.all((pred>=20)&(pred<=settings[name]['cap'])), f'{name} forecast invalid')
    return np.all(defined & ~censored,axis=1)


def paired_effect(values: list[np.ndarray]) -> dict:
    if any(len(x) == 0 for x in values):
        return {'estimate':None,'interval':None,'n':sum(map(len,values))}
    return paired_bootstrap(values,np.random.default_rng(152739))


def score(truth: np.ndarray, forecast: np.ndarray) -> dict:
    if not len(truth):
        return {'n':0,'mae':None,'bias':None,'absolute_error_p90':None}
    delta = forecast-truth
    return {'n':len(truth),'mae':float(np.mean(np.abs(delta))),'bias':float(np.mean(delta)),
            'absolute_error_p90':float(np.quantile(np.abs(delta),.9))}


def match_score(actual: dict, expected: dict, label: str) -> None:
    for key in ('n','mae','bias','absolute_error_p90'):
        left,right = actual[key],expected[key]
        require((left is None and right is None) or
                (left is not None and right is not None and np.isclose(left,right,rtol=1e-10,atol=1e-10)),
                f'score mismatch: {label}/{key}')


def match_effect(actual: dict, expected: dict, label: str) -> None:
    if actual['estimate'] is None:
        require(expected['estimate'] is None and expected['percentile_95'] is None, f'effect mismatch {label}')
    else:
        checks = agreement(actual,expected)
        require(all(checks.values()), f'effect mismatch {label}')


def loss_arrays(d: dict, mask: np.ndarray) -> dict:
    truth = d['continuous'][mask]
    values = {name:np.abs(d[name][mask]-truth) for name in BASE_METHODS}
    for family in ('large3200','control480'):
        error = np.abs(d[family][mask]-truth[...,None])
        for i in range(3):
            values[f'{family}_{i}'] = error[...,i]
        values[f'{family}_mean_individual_loss'] = error.mean(axis=-1)
    values['large3200_prediction_ensemble'] = np.abs(d['large3200'][mask].mean(axis=-1)-truth)
    return values


def verify_statistics(rows: dict, saved: dict, settings: dict) -> dict:
    """Recompute scores, signed biases and all stored paired contrasts."""
    losses, per_seed, independent_scores = [], {}, {}
    for seed,d in rows.items():
        mask = check_rows(d,len(d['case_id']),settings)
        record = saved['per_seed'][str(seed)]
        require(record['n'] == len(mask) and record['paired_n'] == mask.sum(), 'paired sample size mismatch')
        for key,actual in [('censored_by_arm',d['continuous_censored'].sum(axis=0)),
                           ('undefined_by_arm',(~d['continuous_defined']).sum(axis=0)),
                           ('early_by_arm',d['continuous_early'].sum(axis=0)),
                           ('fit_fallbacks_by_arm',d['fit_fallback'].sum(axis=0))]:
            require(record[key] == dict(zip(ARMS,actual.astype(int).tolist())),f'{key} mismatch')
        values = loss_arrays(d,mask)
        losses.append(values)
        y = d['continuous'][mask]
        independent_scores[seed] = {}
        for ai, arm in enumerate(ARMS):
            stored = record['scores'][arm]
            scores = {method: score(y[:,ai],d[method][mask,ai]) for method in BASE_METHODS}
            independent_scores[seed][arm] = scores
            for method in BASE_METHODS:
                match_score(scores[method], stored[method],f'{seed}/{arm}/{method}')
            ensemble = d['large3200'][mask,ai].mean(axis=1)
            scores['large3200_prediction_ensemble'] = score(y[:,ai],ensemble)
            match_score(scores['large3200_prediction_ensemble'],stored['large3200_prediction_ensemble'],f'{seed}/{arm}/ensemble')
            for family in ('large3200','control480'):
                for i in range(3):
                    scores[f'{family}_{i}'] = score(y[:,ai],d[family][mask,ai,i])
                    match_score(scores[f'{family}_{i}'],stored[f'{family}_{i}'],f'{seed}/{arm}/{family}/{i}')
                expected = float(values[f'{family}_mean_individual_loss'][:,ai].mean()) if mask.any() else None
                found = stored[f'{family}_mean_individual_mae']
                require((expected is None and found is None) or (expected is not None and np.isclose(expected,found,rtol=1e-10,atol=1e-10)), 'network mean-individual mismatch')
            diagnostics = record['diagnostics'][arm]
            cap, control_cap = settings['large3200']['cap'], settings['control480']['cap']
            observed = d['continuous_defined'][:,ai] & ~d['continuous_censored'][:,ai]
            cap_hits = {'window_fit':int(np.count_nonzero(d['window_fit'][:,ai] == cap)),
                        'physics_large':int(np.count_nonzero(d['physics_large'][:,ai] == cap)),
                        'large3200_per_initialization':np.sum(d['large3200'][:,ai] == cap,axis=0).tolist(),
                        'control480_per_initialization':np.sum(d['control480'][:,ai] == control_cap,axis=0).tolist()}
            above = {'large3200':int(np.count_nonzero(observed & (d['continuous'][:,ai] > cap))),
                     'control480':int(np.count_nonzero(observed & (d['continuous'][:,ai] > control_cap)))}
            require(cap_hits == diagnostics['cap_hits'] and above == diagnostics['observed_true_above_cap'],
                    f'{seed}/{arm} cap diagnostics mismatch')
        labels, counts = np.unique(d['fit_status'], return_counts=True)
        elapsed = d['fit_seconds']
        per_seed[str(seed)] = {'n':len(mask),'paired_n':int(mask.sum()),
                               'excluded':int((~mask).sum()), 'fit_feasible':int(d['fit_success'].sum()),
                               'fit_fallbacks':int(d['fit_fallback'].sum()),
                               'fit_status_counts':{str(k):int(v) for k,v in zip(labels,counts)},
                               'fit_seconds':{'n':int(elapsed.size), 'median':float(np.median(elapsed)),
                                              'p95':float(np.quantile(elapsed,.95)), 'max':float(elapsed.max())}}
    aggregate = {}
    for arm in ARMS:
        aggregate[arm] = {}
        names = list(independent_scores[next(iter(rows))][arm])
        for name in names + ['large3200_mean_individual','control480_mean_individual']:
            family = name.removesuffix('_mean_individual') if name.endswith('_mean_individual') else None
            seed_values = []
            n_total = 0
            for seed in rows:
                ss = independent_scores[seed][arm]
                items = [ss[f'{family}_{i}'] for i in range(3)] if family else [ss[name]]
                if items[0]['n']:
                    n_total += items[0]['n']
                    seed_values.append({'mae':float(np.mean([v['mae'] for v in items])),
                                        'bias':float(np.mean([v['bias'] for v in items]))})
            value = {'n_total':n_total, 'seeds_with_rows':len(seed_values),
                     'mae':float(np.mean([v['mae'] for v in seed_values])) if seed_values else None,
                     'bias':float(np.mean([v['bias'] for v in seed_values])) if seed_values else None}
            stored = saved['aggregate']['arms'][arm][name]
            for key, actual in value.items():
                expected = stored[key]
                require((actual is None and expected is None) or
                        (actual is not None and expected is not None and np.isclose(actual,expected,rtol=1e-10,atol=1e-10)),
                        f'aggregate mismatch {arm}/{name}/{key}')
            aggregate[arm][name] = value
    effects = {'within_arm':{},'contrast_change':{},'deterioration':{}}
    for ai, arm in enumerate(ARMS):
        effects['within_arm'][arm] = {}
        for name,reference in REFERENCES.items():
            value = paired_effect([x['window_fit'][:,ai]-x[reference][:,ai] for x in losses])
            match_effect(value,saved['within_arm_fit_contrasts'][arm][name],f'{arm}/{name}')
            effects['within_arm'][arm][name] = value
    for ai, arm in ((2,'dephasing'),(1,'impure')):
        effects['contrast_change'][arm],effects['deterioration'][arm] = {},{}
        for name,reference in REFERENCES.items():
            value = paired_effect([(x['window_fit'][:,ai]-x[reference][:,ai]) -
                                   (x['window_fit'][:,0]-x[reference][:,0]) for x in losses])
            match_effect(value,saved['contrast_change'][arm][name],f'{arm}/{name}/change')
            effects['contrast_change'][arm][name] = value
        for name in losses[0]:
            value = paired_effect([x[name][:,ai]-x[name][:,0] for x in losses])
            match_effect(value,saved['within_method_deterioration'][arm][name],f'{arm}/{name}/deterioration')
            effects['deterioration'][arm][name] = value
    return {'per_seed':per_seed,'aggregate':aggregate,'effects':effects}


def verify_sample(rows: dict, settings: dict) -> dict:
    """Regenerate first/last case and replay fits and authenticated predictors."""
    from scripts.dimer_window_challenge import load_frozen
    from src.evaluation.dimer_stress import generate_matched_cases
    from src.evaluation.dimer_window_fit import fit_window

    frozen = load_frozen()  # Preflight authenticates checkpoints before deserialization.
    checked = 0
    max_forecast_error = max_label_error = 0.
    for seed, d in rows.items():
        for index in (0,len(d['case_id'])-1):
            regenerated = generate_matched_cases(seed,index)
            for ai, arm in enumerate(ARMS):
                case = regenerated[arm]
                require(np.array_equal(case.counts,d['counts'][index,ai])
                        and np.array_equal(case.window,d['window'][index,ai]), f'sample acquisition mismatch {seed}/{index}/{arm}')
                for name in ('continuous','grid','threshold_exposure'):
                    a,b = getattr(case.labels,name),d[name][index,ai]
                    require(np.isclose(a,b,rtol=0,atol=1e-7,equal_nan=True), f'sample label mismatch {seed}/{index}/{arm}/{name}')
                    if np.isfinite(a) and np.isfinite(b):
                        max_label_error = max(max_label_error,float(abs(a-b)))
                for name in ('continuous_defined','continuous_censored','grid_censored','low_initial_coherence'):
                    require(getattr(case.labels,name) == d[name][index,ai], f'sample flag mismatch {name}')
                parameters = case.parameters
                actual = [parameters.J, parameters.x, parameters.k, parameters.s, parameters.tau]
                require(np.allclose(actual, d['parameters'][index], rtol=0, atol=1e-14),
                        f'sample parameters mismatch {seed}/{index}/{arm}')
                x = case.window
                try:
                    fit = fit_window(x.copy())
                    success = bool(fit.success and np.isfinite(fit.threshold) and fit.threshold > 0)
                    status = str(fit.status)
                    raw = fit.threshold if success else settings['large3200']['median']
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    success, status = False, f'exception: {exc}'
                    raw = settings['large3200']['median']
                require(success == d['fit_success'][index,ai] and status == d['fit_status'][index,ai],
                        'sample fit status mismatch')
                capped = np.clip(raw,20,settings['large3200']['cap'])
                require(np.isclose(capped,d['window_fit'][index,ai],rtol=1e-6,atol=1e-5), 'sample physical fit mismatch')
                max_forecast_error = max(max_forecast_error,float(abs(capped-d['window_fit'][index,ai])))
                slope, _ = frozen['physical_prediction'](x[None,...],np.array([20.]),settings['large3200']['selected'])
                require(np.allclose(slope,d['physics_large'][index,ai],rtol=0,atol=1e-6), 'sample slope mismatch')
                for family in ('large3200','control480'):
                    cap = settings[family]['cap']
                    pred = np.clip(np.array([model.predict(x.copy(),20.,1.).t_decoh_predicted
                                             for model in frozen['models'][family]]),20,cap)
                    err = np.max(np.abs(pred-d[family][index,ai]))
                    require(err <= 1e-6, f'sample {family} prediction mismatch')
                    max_forecast_error = max(max_forecast_error,float(err))
                checked += 1
    return {'matched_cases':checked//3,'arm_windows':checked,'max_abs_label_error':max_label_error,
            'max_abs_forecast_error':max_forecast_error,
            'checkpoint_note':'Authenticated checkpoints were deserialized only for this sampled replay.'}


def verify(root: Path) -> dict:
    manifest, summary = read_json(root/'manifest.json'),read_json(root/'summary.json')
    phase = manifest['phase']
    expected_seeds = {'pilot':[152721], 'final':[152731,152732,152733]}
    expected_n = {'pilot':12, 'final':200}
    require(phase in expected_seeds and manifest['schema_version'] == 2
            and manifest['seeds'] == expected_seeds[phase] and manifest['n_per_seed'] == expected_n[phase]
            and manifest['arms'] == list(ARMS) and manifest['feature_names'] == list(FEATURES)
            and manifest['model_seeds'] == [20261350,20261351,20261352]
            and manifest['bootstrap_seed'] == 152739 and manifest['bootstrap_resamples'] == 5000,
            'study design identity mismatch')
    obs = manifest['observation']
    require(obs == {'times':list(range(20)), 'prediction_time':20., 'settings_per_time':9,
                    'shots_per_setting':1000, 'feature_count':15}, 'observation protocol mismatch')
    expected_files = {f'seed_{seed}.npz' for seed in expected_seeds[phase]}
    require(set(manifest['raw_sha256']) == expected_files, 'raw archive inventory mismatch')
    checked_file_hashes(root,manifest['raw_sha256'])
    expected_sources = {'scripts/dimer_assumption_check.py', 'scripts/dimer_window_challenge.py',
                        'src/evaluation/dimer_stress.py', 'src/evaluation/dimer_prefix.py',
                        'src/evaluation/dimer_window_fit.py', 'src/physics/dimer_modes.py',
                        'src/physics/dimer_exposure.py', 'scripts/replay_frozen_predictions.py'}
    require(set(manifest['source_sha256']) == expected_sources, 'source hash inventory mismatch')
    expected_checkpoints = {f'models/{arm}_{seed}{suffix}' for arm in ('large3200','control480')
                            for seed in manifest['model_seeds'] for suffix in ('.pt','_kind.json')}
    require(set(manifest['checkpoint_sha256']) == expected_checkpoints, 'checkpoint hash inventory mismatch')
    require(np.isclose(manifest['dephasing_rate'],np.pi*.1**2*.2/4,rtol=0,atol=1e-15),
            'dephasing rate mismatch')
    source = provenance_hashes(REPO,manifest['source_sha256'])
    checkpoint_root = REPO/'experiments/results/kondo_initial_size_20261213'
    checkpoints = provenance_hashes(checkpoint_root,manifest['checkpoint_sha256'])
    require(not source['changed'] and not source['missing'], 'source hash drift')
    require(not checkpoints['changed'] and not checkpoints['missing'], 'checkpoint hash drift')
    require(file_hash(checkpoint_root/'evidence_manifest.json') == manifest['evidence_manifest_sha256'],
            'evidence manifest hash drift')
    # Independently recompute own-arm scales from authenticated frozen development.
    from scripts.replay_frozen_predictions import STUDIES, archive, preflight
    source_root, _, source_manifest, _ = preflight(STUDIES[1])
    dev = archive(source_root,source_manifest,'development.npz')
    metadata = json.loads(str(dev['metadata']))
    settings = manifest['settings']
    require('physical_selection.json' in source_manifest, 'physical selections are not authenticated')
    frozen_selection = read_json(source_root/'physical_selection.json')
    for family, ids in [('large3200',dev['train_idx']),('control480',np.asarray(metadata['control_train_indices']))]:
        training = dev['t_decoh_abs'][ids]
        require(np.isclose(settings[family]['median'],np.median(training),rtol=0,atol=1e-6)
                and np.isclose(settings[family]['cap'],training.max(),rtol=0,atol=1e-6)
                and settings[family]['selected'] == frozen_selection[family]['selected'],
                f'{family} train scale or physical selection drift')
    rows = {seed:load_npz(root/f'seed_{seed}.npz') for seed in expected_seeds[phase]}
    for seed,d in rows.items():
        require(len(d['case_id']) == expected_n[phase],f'{seed} cohort size mismatch')
    statistics = verify_statistics(rows,summary,settings)
    sample = verify_sample(rows,settings)
    return {'status':'verified','phase':phase,'source_integrity':source,'checkpoint_integrity':checkpoints,
            'archives_checked':len(expected_files),'statistics':statistics,'sample_replay':sample,
            'notes':['All scores use the same matched defined, uncensored case mask across three arms.',
                     'Raw counts independently reconstruct the entire feature window; sampled cases and model predictions are replayed.',
                     'Stored fit seconds are checked for finite nonnegative values; original runtimes are not reproducible from arrays.']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if (args.output.resolve().is_relative_to((REPO/'experiments/results').resolve())
            or args.output.resolve().is_relative_to(args.root.resolve())):
        parser.error('output must be outside results and input')
    with args.output.open('x') as out:
        try:
            report = verify(args.root)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            report = {'status':'failed','error':str(exc)}
        out.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if report['status'] != 'verified':
        parser.exit(1,'verification failed; see report\n')


if __name__ == '__main__':
    main()
