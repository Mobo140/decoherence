#!/usr/bin/env python3
"""Matched two-arm evaluation of a fitted preparation impurity nuisance.

Pilot reuses authenticated E pilot measurements. Final uses new seeded cases;
no arm labels, true parameters, or targets are passed to either predictor.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
import torch

from scripts import dimer_window_challenge as challenge
from scripts.verify_dimer_evidence import paired_bootstrap
from src.evaluation.dimer_preparation_fit import fit_window as fit_preparation
from src.evaluation.dimer_prefix import window_from_counts

ROOT = Path(__file__).resolve().parents[1]
E_PILOT = ROOT/'experiments/results/dimer_readout_20261215/assumptions_pilot'
SEEDS = {'pilot': (152721,), 'final': (152771, 152772, 152773)}
N_PER_SEED = {'pilot': 12, 'final': 200}
ARMS = ('nominal', 'impure')
BOOTSTRAP_SEED = 152779
SOURCES = ('scripts/dimer_preparation_study.py', 'src/evaluation/dimer_preparation_fit.py',
           'src/evaluation/dimer_window_fit.py', 'src/evaluation/dimer_stress.py',
           'src/evaluation/dimer_prefix.py', 'src/physics/dimer_modes.py',
           'src/physics/dimer_exposure.py', 'scripts/dimer_window_challenge.py',
           'scripts/replay_frozen_predictions.py', 'scripts/verify_dimer_evidence.py')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_out(path: Path) -> None:
    target = path.resolve()
    results = (ROOT/'experiments/results').resolve()
    if target.is_relative_to(results):
        allowed = results/'dimer_readout_20261215'
        if not target.is_relative_to(allowed):
            raise ValueError('output must be outside legacy results')
        parts = target.relative_to(allowed).parts
        if len(parts) != 1 or not parts[0].startswith('preparation_'):
            raise ValueError('results output must be a new preparation directory')
    path.mkdir(parents=True, exist_ok=False)


def check_input(data: dict, n: int) -> None:
    if not np.array_equal(data['case_id'], np.arange(n)):
        raise ValueError('invalid case IDs or ordering')
    if (data['window'].shape != (n,2,20,15) or data['window'].dtype != np.float32
            or data['counts'].shape != (n,2,20,9,4) or data['parameters'].shape != (n,5)):
        raise ValueError('invalid paired input shape')
    if not np.isfinite(data['parameters']).all():
        raise ValueError('invalid hidden parameter diagnostics')
    for i in range(n):
        for arm in range(2):
            if not np.array_equal(window_from_counts(data['counts'][i,arm]),data['window'][i,arm]):
                raise ValueError('window and saved counts disagree')
    for name in ('continuous_defined','continuous_censored','continuous_early'):
        if data[name].shape != (n,2) or data[name].dtype != bool:
            raise ValueError(f'invalid {name} flags')
    defined,censored,truth = data['continuous_defined'],data['continuous_censored'],data['continuous']
    if (truth.shape != (n,2) or np.any(censored & ~defined) or not np.isfinite(truth[defined]).all()
            or not np.isnan(truth[~defined]).all() or np.any((truth[defined]<0)|(truth[defined]>800))
            or np.any(truth[censored] != 800)
            or not np.array_equal(data['continuous_early'], defined & ~censored & (truth<=20))):
        raise ValueError('invalid continuous labels')
    if (not np.array_equal(defined[:,0],defined[:,1]) or not np.array_equal(censored[:,0],censored[:,1])
            or not np.allclose(truth[:,0],truth[:,1],rtol=0,atol=1e-8,equal_nan=True)):
        raise ValueError('nominal and impure targets violate relative-coherence invariance')


def preparation_fit(window: np.ndarray, median: float, cap: float, fitter=fit_preparation) -> dict:
    """Apply the same fit to a window alone; failures use train median."""
    start = perf_counter()
    try:
        fit = fitter(np.asarray(window,dtype=np.float32).copy())
        success = bool(fit.success and np.isfinite(fit.threshold) and fit.threshold > 0)
        details = {'J':float(fit.J), 'k':float(fit.k), 'epsilon':float(fit.impurity),
                   'threshold':float(fit.threshold), 'objective':float(fit.objective),
                   'signal_strength':float(fit.signal_strength), 'status':str(fit.status),
                   'iterations':int(fit.iterations), 'retries':int(fit.retries)}
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        success = False
        details = {'J':np.nan,'k':np.nan,'epsilon':np.nan,'threshold':np.nan,
                   'objective':np.nan,'signal_strength':np.nan,'status':f'exception: {exc}',
                   'iterations':0,'retries':0}
    raw = details['threshold'] if success else median
    return {**details,'success':success,'fallback':not success,'raw':float(raw),
            'capped':float(np.clip(raw,20.,cap)),'seconds':perf_counter()-start}


def infer_only_windows(windows: np.ndarray, frozen: dict) -> dict:
    """Flatten first: no row metadata or arm identifier reaches a predictor."""
    windows = np.asarray(windows,dtype=np.float32)
    if windows.ndim != 4 or windows.shape[1:] != (2,20,15) or not np.isfinite(windows).all():
        raise ValueError('expected (cases,2,20,15) measured windows')
    n = len(windows)
    flat = windows.reshape(-1,20,15)
    old = challenge.infer_windows(flat,frozen)
    result = {key:np.asarray(value).reshape((n,2)+value.shape[1:]) for key,value in old.items()}
    bounds = frozen['settings']['large3200']
    fits = [preparation_fit(window,bounds['median'],bounds['cap']) for window in flat]
    for key in ('J','k','epsilon','threshold','objective','signal_strength','status',
                'iterations','retries','success','fallback','raw','capped','seconds'):
        result[f'prep_{key}'] = np.asarray([fit[key] for fit in fits]).reshape(n,2)
    return result


def input_data(phase: str, seed: int, n: int) -> tuple[dict, dict]:
    """Read the 12 historical pilot pairs or generate only the two final arms."""
    if phase == 'pilot':
        from scripts.dimer_assumption_check import validated_arrays
        manifest, rows = validated_arrays(E_PILOT)
        if manifest['phase'] != 'pilot' or list(rows) != [seed] or n != 12:
            raise ValueError('unexpected E pilot identity')
        from scripts.verify_dimer_evidence import provenance_hashes
        for base,key in [(ROOT,'source_sha256'),(ROOT/'experiments/results/kondo_initial_size_20261213','checkpoint_sha256')]:
            check = provenance_hashes(base,manifest[key])
            if check['changed'] or check['missing']:
                raise ValueError(f'E pilot provenance mismatch: {key}')
        original = rows[seed]
        keys = ('counts','window','continuous','continuous_censored','continuous_defined','continuous_early')
        data = {key:original[key][:,:2].copy() for key in keys}
        data.update({'case_id':original['case_id'].copy(),'parameters':original['parameters'].copy()})
        provenance = {'pilot_manifest_sha256':digest(E_PILOT/'manifest.json'),
                      'pilot_raw_sha256':manifest['raw_sha256']}
    else:
        from src.evaluation.dimer_stress import generate_matched_cases
        cases = [generate_matched_cases(seed,i) for i in range(n)]
        params = [x['nominal'].parameters for x in cases]
        if any(case['impure'].parameters != case['nominal'].parameters for case in cases):
            raise ValueError('matched arms have different physical parameters')
        data = {'case_id':np.arange(n,dtype=np.int32),
                'parameters':np.asarray([[p.J,p.x,p.k,p.s,p.tau] for p in params]),
                'counts':np.asarray([[c[a].counts for a in ARMS] for c in cases],dtype=np.uint16),
                'window':np.asarray([[c[a].window for a in ARMS] for c in cases],dtype=np.float32)}
        for name in ('continuous','continuous_censored','continuous_defined'):
            data[name] = np.asarray([[getattr(c[a].labels,name) for a in ARMS] for c in cases])
        data['continuous_early'] = (data['continuous_defined'] & ~data['continuous_censored']
                                    & (data['continuous']<=20))
        provenance = {}
    check_input(data,n)
    return data,provenance


def interval(strata: list[np.ndarray]) -> dict | None:
    if any(len(x) == 0 for x in strata):
        return None
    return paired_bootstrap(strata,np.random.default_rng(BOOTSTRAP_SEED))


def metrics(rows: dict[int,dict]) -> dict:
    """Same observed matched-pair mask for every method, with no failure filtering."""
    losses, coverage, diagnostics = [],{},{}
    for seed,d in rows.items():
        truth = d['continuous']
        mask = np.all(d['continuous_defined'] & ~d['continuous_censored'],axis=1)
        y = truth[mask]
        known = {'nuisance':d['prep_capped'][mask], 'pure':d['window_fit'][mask],
                 'median':d['median_large'][mask], 'slope':d['physics_large'][mask]}
        network = d['large3200'][mask]
        loss = {name:np.abs(value-y) for name,value in known.items()}
        loss['network_individual_mean'] = np.mean(np.abs(network-y[...,None]),axis=-1)
        loss['network_ensemble'] = np.abs(network.mean(axis=-1)-y)
        losses.append(loss)
        coverage[str(seed)] = {'n':len(mask),'paired_n':int(mask.sum()),'excluded':int((~mask).sum()),
            'censored_by_arm':d['continuous_censored'].sum(axis=0).astype(int).tolist(),
            'undefined_by_arm':(~d['continuous_defined']).sum(axis=0).astype(int).tolist(),
            'early_by_arm':d['continuous_early'].sum(axis=0).astype(int).tolist(),
            'old_fit_failures':d['fit_fallback'].sum(axis=0).astype(int).tolist(),
            'new_fit_failures':d['prep_fallback'].sum(axis=0).astype(int).tolist()}
        diagnostics[str(seed)] = {}
        for ai, arm in enumerate(ARMS):
            results = {}
            for name,pred in known.items():
                residual = pred[:,ai]-y[:,ai]
                results[name] = {'n':len(residual),'mae':float(np.mean(np.abs(residual))) if len(residual) else None,
                                 'bias':float(np.mean(residual)) if len(residual) else None}
            residual = network[:,ai,:]-y[:,ai,None]
            results['network_individual_mean'] = {'n':len(residual),'mae':float(np.mean(np.abs(residual))) if len(residual) else None,
                                                   'bias':float(np.mean(residual)) if len(residual) else None}
            ensemble = network[:,ai,:].mean(axis=-1)-y[:,ai]
            results['network_ensemble'] = {'n':len(ensemble),'mae':float(np.mean(np.abs(ensemble))) if len(ensemble) else None,
                                           'bias':float(np.mean(ensemble)) if len(ensemble) else None}
            for prefix in ('fit','prep'):
                valid = d[f'{prefix}_success'][:,ai]
                errors = {}
                for field,column in [('J',0),('k',2)]:
                    diff = d[f'{prefix}_{field}'][valid,ai]-d['parameters'][valid,column]
                    errors[field] = {'n':len(diff),'mae':float(np.mean(np.abs(diff))) if len(diff) else None,
                                     'bias':float(np.mean(diff)) if len(diff) else None}
                results[f'{prefix}_parameter_error'] = errors
            valid = d['prep_success'][:,ai]
            delta = d['prep_epsilon'][valid,ai] - (.1 if arm == 'impure' else 0.)
            results['epsilon_error'] = {'n':len(delta),'mae':float(np.mean(np.abs(delta))) if len(delta) else None,
                                        'bias':float(np.mean(delta)) if len(delta) else None}
            diagnostics[str(seed)][arm] = results
    paired = {}
    for ai,arm in enumerate(ARMS):
        for a,b in [('nuisance','network_individual_mean'),('nuisance','pure'),
                    ('nuisance','network_ensemble'),('pure','network_individual_mean')]:
            paired[f'{arm}/{a}_minus_{b}'] = interval([x[a][:,ai]-x[b][:,ai] for x in losses])
    paired['impure_minus_nominal_change_in_nuisance_minus_pure'] = interval(
        [(x['nuisance'][:,1]-x['pure'][:,1])-(x['nuisance'][:,0]-x['pure'][:,0]) for x in losses])
    aggregate = {}
    for arm in ARMS:
        aggregate[arm] = {}
        for method in ('nuisance','pure','median','slope','network_individual_mean','network_ensemble'):
            vals = [d[arm][method] for d in diagnostics.values() if d[arm][method]['n']]
            aggregate[arm][method] = {'n':sum(x['n'] for x in vals),
                'mae':float(np.mean([x['mae'] for x in vals])) if vals else None,
                'bias':float(np.mean([x['bias'] for x in vals])) if vals else None}
    return {'coverage':coverage,'per_seed':diagnostics,'aggregate':aggregate,'paired':paired,
            'primary':'impure/nuisance_minus_network_individual_mean',
            'mask':'both arms defined and uncensored; retain early events and failed fits with median fallback'}


def check_forecasts(data: dict, settings: dict) -> None:
    """Validate fits, flags, caps, timings and every method without re-fitting."""
    n = len(data['case_id'])
    shape = (n,2)
    cap,median = settings['large3200']['cap'],settings['large3200']['median']
    for prefix in ('fit','prep'):
        success, fallback = data[f'{prefix}_success'],data[f'{prefix}_fallback']
        if (success.shape != shape or fallback.shape != shape or success.dtype != bool
                or fallback.dtype != bool or not np.array_equal(fallback,~success)):
            raise ValueError(f'{prefix} fit flags invalid')
        for name in ('J','k','status','iterations','retries','seconds'):
            if data[f'{prefix}_{name}'].shape != shape:
                raise ValueError(f'{prefix}_{name} shape invalid')
        if (data[f'{prefix}_status'].dtype.kind != 'U' or np.any(data[f'{prefix}_status'] == '')
                or np.any((data[f'{prefix}_status'] == 'converged') != success)
                or not np.isfinite(data[f'{prefix}_seconds']).all() or np.any(data[f'{prefix}_seconds'] < 0)
                or not np.issubdtype(data[f'{prefix}_iterations'].dtype,np.integer)
                or not np.issubdtype(data[f'{prefix}_retries'].dtype,np.integer)
                or np.any(data[f'{prefix}_iterations'] < 0)
                or np.any((data[f'{prefix}_retries'] < 0)|(data[f'{prefix}_retries'] > 1))
                or not np.isfinite(data[f'{prefix}_J'][success]).all()
                or not np.isfinite(data[f'{prefix}_k'][success]).all()
                or np.any((data[f'{prefix}_J'][success]<.4)|(data[f'{prefix}_J'][success]>1.2))
                or np.any((data[f'{prefix}_k'][success]<0)|(data[f'{prefix}_k'][success]>1))):
            raise ValueError(f'{prefix} fit feasibility or timing invalid')
        if prefix == 'prep':
            epsilon = data['prep_epsilon']
            if epsilon.shape != shape or not np.isfinite(epsilon[success]).all() or np.any((epsilon[success]<0)|(epsilon[success]>.5)):
                raise ValueError('impurity estimate invalid')
        threshold = data['prep_threshold'] if prefix == 'prep' else data['fit_raw']
        raw = data['prep_raw'] if prefix == 'prep' else data['window_fit_raw']
        capped = data['prep_capped'] if prefix == 'prep' else data['window_fit']
        expected = np.where(success,threshold,median)
        if (threshold.shape != shape or not np.isfinite(expected).all()
                or np.any(success & (threshold <= 0))
                or not np.allclose(raw,expected,rtol=0,atol=1e-10)
                or not np.allclose(capped,np.clip(expected,20,cap),rtol=0,atol=1e-10)):
            raise ValueError(f'{prefix} fallback or cap invalid')
    for name in ('median_large','physics_large'):
        value = data[name]
        if value.shape != shape or not np.isfinite(value).all() or np.any((value<20)|(value>cap)):
            raise ValueError(f'{name} forecast invalid')
    if not np.allclose(data['median_large'],np.clip(median,20,cap),rtol=0,atol=1e-10):
        raise ValueError('median forecast mismatch')
    for arm in ('large3200','control480'):
        value = data[arm]
        if (value.shape != (n,2,3) or not np.isfinite(value).all()
                or np.any((value<20)|(value>settings[arm]['cap']))):
            raise ValueError(f'{arm} forecasts invalid')


def _near_equal(a, b) -> bool:
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys() == b.keys() and all(_near_equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a) == len(b) and all(_near_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
        return bool(np.isclose(a,b,rtol=1e-10,atol=1e-10))
    return a == b


def check_bath(manifest: dict) -> None:
    from src.physics.kondo_bath import bath_rate
    source = hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()
    if source != manifest['bath_rate_source_sha256']:
        raise ValueError('bath_rate source changed')
    actual = digest(ROOT/'src/physics/kondo_bath.py')
    if actual != manifest['kondo_bath_file_sha256']:
        from scripts.dimer_calibration_inputs import load_source
        context = load_source()
        allowed = context.get('allowed_kondo_hashes',set())
        if (not context['verification'].get('manifest_matches_pinned_commit',False)
                or actual not in allowed or manifest['kondo_bath_file_sha256'] not in allowed):
            raise ValueError('bath file is not an authenticated source variant')


def check_frozen_metadata(manifest: dict) -> None:
    """Authenticate source, checkpoints and train-only model bounds."""
    from scripts.replay_frozen_predictions import STUDIES, archive, preflight
    root,design,evidence,_ = preflight(STUDIES[1])
    if (digest(root/'evidence_manifest.json') != manifest['evidence_manifest_sha256']
            or design['model_seeds'] != manifest['model_seeds']):
        raise ValueError('frozen evidence identity changed')
    expected = {f'models/{arm}_{seed}{ext}' for arm in ('large3200','control480')
                for seed in design['model_seeds'] for ext in ('.pt','_kind.json')}
    if set(manifest['checkpoint_sha256']) != expected:
        raise ValueError('checkpoint inventory invalid')
    for name,value in manifest['checkpoint_sha256'].items():
        if evidence.get(name) != value or digest(root/name) != value:
            raise ValueError(f'checkpoint hash mismatch: {name}')
    development = archive(root,evidence,'development.npz')
    metadata = json.loads(str(development['metadata']))
    selection = json.loads((root/'physical_selection.json').read_text())
    for arm,idx in [('large3200',development['train_idx']),
                    ('control480',np.asarray(metadata['control_train_indices']))]:
        setting = manifest['settings'][arm]
        truth = development['t_decoh_abs'][idx]
        if (not np.isclose(setting['median'],np.median(truth),rtol=0,atol=1e-6)
                or not np.isclose(setting['cap'],truth.max(),rtol=0,atol=1e-6)
                or setting['selected'] != selection[arm]['selected']):
            raise ValueError(f'{arm} train-only scales or slope selection changed')


def verify(path: Path) -> dict:
    """Authenticate inputs and recalculate summaries from stored arrays only."""
    manifest = json.loads((path/'manifest.json').read_text())
    phase = manifest['phase']
    if (manifest.get('schema') != 'dimer_preparation_study_v1' or phase not in SEEDS
            or manifest['seeds'] != list(SEEDS[phase]) or manifest['n_per_seed'] != N_PER_SEED[phase]
            or manifest['arms'] != list(ARMS) or manifest['bootstrap_seed'] != BOOTSTRAP_SEED
            or manifest['bootstrap_resamples'] != 5000):
        raise ValueError('unexpected study identity')
    if set(manifest['source_sha256']) != set(SOURCES):
        raise ValueError('source inventory changed')
    for name,value in manifest['source_sha256'].items():
        if digest(ROOT/name) != value:
            raise ValueError(f'source changed: {name}')
    check_bath(manifest)
    check_frozen_metadata(manifest)
    if digest(path/'summary.json') != manifest['summary_sha256']:
        raise ValueError('summary hash mismatch')
    if phase == 'pilot':
        pilot = manifest['pilot_provenance']
        if digest(E_PILOT/'manifest.json') != pilot['pilot_manifest_sha256']:
            raise ValueError('pilot manifest changed')
        for name,value in pilot['pilot_raw_sha256'].items():
            if digest(E_PILOT/name) != value:
                raise ValueError(f'pilot input changed: {name}')
        from scripts.verify_dimer_evidence import provenance_hashes
        e_manifest = json.loads((E_PILOT/'manifest.json').read_text())
        for base,key in [(ROOT,'source_sha256'),
                         (ROOT/'experiments/results/kondo_initial_size_20261213','checkpoint_sha256')]:
            status = provenance_hashes(base,e_manifest[key])
            if status['changed'] or status['missing']:
                raise ValueError(f'pilot provenance changed: {key}')
    names = {f'seed_{seed}.npz' for seed in SEEDS[phase]}
    if set(manifest['raw_sha256']) != names:
        raise ValueError('raw archive inventory invalid')
    rows = {}
    for seed in SEEDS[phase]:
        name = f'seed_{seed}.npz'
        if digest(path/name) != manifest['raw_sha256'][name]:
            raise ValueError(f'raw hash mismatch: {name}')
        with np.load(path/name,allow_pickle=False) as archive:
            data = {key:archive[key] for key in archive.files}
        check_input(data,N_PER_SEED[phase])
        check_forecasts(data,manifest['settings'])
        if phase == 'pilot':
            with np.load(E_PILOT/f'seed_{seed}.npz',allow_pickle=False) as e:
                for key in ('counts','window','continuous','continuous_censored','continuous_defined','continuous_early'):
                    if not np.array_equal(data[key],e[key][:,:2],equal_nan=True):
                        raise ValueError(f'pilot input mismatch: {key}')
                for key in ('case_id','parameters'):
                    if not np.array_equal(data[key],e[key],equal_nan=True):
                        raise ValueError(f'pilot identity mismatch: {key}')
        rows[seed] = data
    recalculated = metrics(rows)
    if not _near_equal(recalculated,json.loads((path/'summary.json').read_text())):
        raise ValueError('saved summary differs from recomputed metrics')
    return {'status':'verified','phase':phase,'summary':recalculated}


def run(phase: str, out: Path) -> None:
    from src.physics.kondo_bath import bath_rate
    if phase not in SEEDS:
        raise ValueError('invalid phase')
    reserved = set(SEEDS['pilot']) | {152651, 152652, 152653, 152731, 152732, 152733}
    if len(set(SEEDS['final'])) != 3 or set(SEEDS['final']) & reserved:
        raise ValueError('fresh cohort seed collision')
    frozen = challenge.load_frozen()
    safe_out(out)
    rows,provenance = {},{}
    for seed in SEEDS[phase]:
        data,info = input_data(phase,seed,N_PER_SEED[phase])
        data.update(infer_only_windows(data['window'],frozen))
        check_forecasts(data,frozen['settings'])
        rows[seed] = data
        provenance.update(info)
        np.savez_compressed(out/f'seed_{seed}.npz',**data)
    summary = metrics(rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    manifest = {'schema':'dimer_preparation_study_v1','phase':phase,'seeds':list(SEEDS[phase]),
        'n_per_seed':N_PER_SEED[phase],'arms':list(ARMS), 'bootstrap_seed':BOOTSTRAP_SEED,
        'bootstrap_resamples':5000, 'model_seeds':list(frozen['model_seeds']),
        'settings':frozen['settings'], 'evidence_manifest_sha256':frozen['evidence_manifest_sha256'],
        'checkpoint_sha256':frozen['checkpoint_sha256'], 'pilot_provenance':provenance,
        'source_sha256':{name:digest(ROOT/name) for name in SOURCES},
        'kondo_bath_file_sha256':digest(ROOT/'src/physics/kondo_bath.py'),
        'bath_rate_source_sha256':hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest(),
        'raw_sha256':{f'seed_{seed}.npz':digest(out/f'seed_{seed}.npz') for seed in SEEDS[phase]},
        'summary_sha256':digest(out/'summary.json'),
        'environment':{'python':platform.python_version(),'numpy':np.__version__,
                       'scipy':scipy.__version__,'torch':torch.__version__},
        'primary':'impure/nuisance_minus_network_individual_mean',
        'scope':'Pilot reuses E pilot inputs; final is three fresh matched two-arm cohorts. No arm labels enter inference.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('pilot','final'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--verify',type=Path)
    args = parser.parse_args()
    if args.verify:
        if args.phase or args.out:
            parser.error('--verify is separate from generation')
        print(json.dumps(verify(args.verify),indent=2,allow_nan=False))
    else:
        if not args.phase or not args.out:
            parser.error('--phase and --out are required')
        run(args.phase,args.out)


if __name__ == '__main__':
    main()
