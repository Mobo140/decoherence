#!/usr/bin/env python3
"""Frozen training and fresh evaluation for the fitted-dimer calibrators.

Training: --development INPUT_FITS --out NEW_DIR. Final: --frozen TRAIN_DIR
--out NEW_DIR. Verification: --verify DIR. No checkpoint is loaded here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import torch

from scripts.verify_dimer_evidence import paired_bootstrap
from src.evaluation.dimer_calibration import (Calibrator, FitFeatures, KNOTS,
    SIGMA_CANDIDATES, SelectedPrior, predict_calibrated, select_prior_sigma, train_calibrator)
from src.evaluation.dimer_prefix import generate_case, window_from_counts
from src.evaluation.dimer_window_fit import fit_window

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (152751, 152752, 152753)
N_FINAL = 400
BOOTSTRAP_SEED = 152759
METHODS = ('raw', 'piecewise', 'median_shift', 'prior')
PAIRS = (('piecewise','prior'), ('piecewise','raw'),
         ('prior','raw'), ('piecewise','median_shift'))
SOURCES = ('scripts/dimer_calibration_study.py', 'scripts/dimer_calibration_inputs.py',
           'src/evaluation/dimer_calibration.py', 'src/evaluation/dimer_prefix.py',
           'src/evaluation/dimer_window_fit.py', 'src/physics/dimer_modes.py',
           'src/physics/dimer_exposure.py',
           'src/data/kondo_physics_features.py', 'scripts/replay_frozen_predictions.py',
           'scripts/verify_dimer_evidence.py')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_npz(path: Path) -> dict:
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key] for key in data.files}


def features(data: dict, mask: np.ndarray | None = None) -> FitFeatures:
    """Construct the strictly label-free feature interface."""
    if mask is None:
        mask = np.ones(len(data['fit_success']), dtype=bool)
    return FitFeatures(J=data['J'][mask], k=data['k'][mask], state_energy=data['state_energy'][mask],
                       raw=data['fit_raw'][mask], success=data['fit_success'][mask])


def model_document(calibrator: Calibrator, prior: SelectedPrior) -> dict:
    cal = asdict(calibrator)
    cal['coefficients'] = calibrator.coefficients.tolist()
    return {'schema':'dimer_calibration_model_v1', 'calibrator':cal,
            'prior':asdict(prior), 'knots':KNOTS.tolist(), 'sigma_candidates':list(SIGMA_CANDIDATES)}


def load_model(doc: dict) -> tuple[Calibrator, SelectedPrior]:
    if (doc['schema'] != 'dimer_calibration_model_v1' or doc['knots'] != KNOTS.tolist()
            or doc['sigma_candidates'] != list(SIGMA_CANDIDATES)):
        raise ValueError('unsupported calibration model schema')
    c = dict(doc['calibrator'])
    c['coefficients'] = np.asarray(c['coefficients'], dtype=float)
    if c['coefficients'].shape != KNOTS.shape or not np.isfinite(c['coefficients']).all() or np.any(np.abs(c['coefficients']) > .5+1e-8):
        raise ValueError('invalid calibration coefficients')
    p = dict(doc['prior'])
    p['validation_mae'] = tuple(p['validation_mae'])
    scores = np.asarray(p['validation_mae'],dtype=float)
    if (p['sigma'] not in SIGMA_CANDIDATES or scores.shape != (len(SIGMA_CANDIDATES),)
            or not np.isfinite(scores).all() or p['sigma'] != SIGMA_CANDIDATES[int(np.argmin(scores))]
            or p['n_validation'] < 1):
        raise ValueError('invalid prior selection')
    if (c['n_train'] < 1 or not 1 <= c['n_successful'] <= c['n_train']
            or not np.isfinite([c['median_residual'],c['train_median'],c['train_max']]).all()
            or not 0 < c['train_median'] <= c['train_max'] or c['train_max'] < 20):
        raise ValueError('invalid training calibrator bounds')
    return Calibrator(**c), SelectedPrior(**p)


def add_predictions(data: dict, calibrator: Calibrator, prior: SelectedPrior) -> None:
    """The predictor sees fitted features only, never labels or hidden truth."""
    prediction = predict_calibrated(features(data), calibrator, prior)
    for name in METHODS:
        data[f'pred_{name}'] = np.asarray(getattr(prediction,name),dtype=float)
    data['fit_fallback'] = ~data['fit_success']


def score(truth: np.ndarray, pred: np.ndarray) -> dict:
    if len(truth) == 0:
        return {'n':0,'mae':None,'bias':None}
    error = pred-truth
    return {'n':len(truth),'mae':float(np.mean(np.abs(error))),'bias':float(np.mean(error))}


def summarize(data_by_seed: dict[int, dict], cap: float) -> dict:
    """Paired whole-trajectory comparisons; censor and undefined are retained."""
    groups = []
    coverage = {}
    for seed, d in data_by_seed.items():
        y = d['truth']
        defined, censored = d['defined'],d['censored']
        if (y.ndim != 1 or defined.shape != y.shape or censored.shape != y.shape
                or d['fit_success'].shape != y.shape or d['fit_success'].dtype != bool):
            raise ValueError('label or fit flag shape mismatch')
        if defined.dtype != bool or censored.dtype != bool or np.any(censored & ~defined):
            raise ValueError('invalid label flags')
        if (not np.isfinite(y[defined]).all() or not np.isnan(y[~defined]).all()
                or np.any(censored & (y != 800))):
            raise ValueError('invalid observed, censored or undefined label')
        known = defined & ~censored
        if ('undefined' in d and not np.array_equal(d['undefined'],~defined)) or (
                'early' in d and not np.array_equal(d['early'],known & (y<=20))):
            raise ValueError('invalid undefined or early flags')
        for name in METHODS:
            p = d[f'pred_{name}']
            if p.shape != y.shape or not np.isfinite(p).all() or np.any((p<20)|(p>cap)):
                raise ValueError(f'invalid {name} predictions')
        coverage[str(seed)] = {'n':len(y), 'known':int(known.sum()), 'undefined':int((~defined).sum()),
                               'censored':int(censored.sum()), 'early_known':int(np.count_nonzero(known & (y<=20))),
                               'fit_failures':int((~d['fit_success']).sum()),
                               'cap_hits':{name:int(np.count_nonzero(d[f'pred_{name}'] == cap)) for name in METHODS}}
        groups.append((d,known))
    output = {'coverage':coverage,'methods':{},'paired':{}}
    for name in METHODS:
        per = [score(d['truth'][mask],d[f'pred_{name}'][mask]) for d,mask in groups]
        nonempty = [x for x in per if x['n']]
        output['methods'][name] = {'n':sum(x['n'] for x in per),
            'mae':float(np.mean([x['mae'] for x in nonempty])) if nonempty else None,
            'bias':float(np.mean([x['bias'] for x in nonempty])) if nonempty else None,
            'per_seed':per}
    for a,b in PAIRS:
        values = [np.abs(d[f'pred_{a}'][mask]-d['truth'][mask])-
                  np.abs(d[f'pred_{b}'][mask]-d['truth'][mask]) for d,mask in groups]
        output['paired'][f'{a}_minus_{b}'] = (paired_bootstrap(values,np.random.default_rng(BOOTSTRAP_SEED))
                                              if all(len(x) for x in values) else None)
    return output


def validate_ids(rows: dict[int, dict], expected_seeds: tuple[int,...], n: int) -> None:
    if tuple(rows) != expected_seeds:
        raise ValueError('unexpected seed set or ordering')
    seen = set()
    for seed,d in rows.items():
        ids = np.asarray(d['case_id'])
        if not np.array_equal(ids,np.arange(n)):
            raise ValueError(f'{seed}: invalid or missing case IDs')
        keys = {(seed,int(i)) for i in ids}
        if len(keys) != n or seen & keys:
            raise ValueError('duplicate trajectory identities')
        seen.update(keys)


def check_development(data: dict, phase: str) -> tuple[np.ndarray,np.ndarray]:
    split = np.asarray(data['split'])
    if split.ndim != 1 or not np.all(np.isin(split,('train','validation'))):
        raise ValueError('invalid development split')
    train, val = split == 'train', split == 'validation'
    expected = {'pilot':(480,120), 'development':(3200,400)}
    if phase not in expected or (int(train.sum()),int(val.sum())) != expected[phase]:
        raise ValueError('development split size/phase mismatch')
    truth, censored = data['truth'],data['censored']
    if truth.shape != split.shape or censored.dtype != bool or censored.shape != split.shape:
        raise ValueError('development label shape mismatch')
    if np.any(censored) or not np.isfinite(truth).all() or np.any(truth <= 0):
        raise ValueError('censored or undefined training/validation labels are not allowed')
    return train,val


def restore_native_development_truth(data: dict, source_truth: np.ndarray) -> dict:
    """Restore authenticated source precision only after an exact value check.

    The frozen extraction widened these float32 labels to float64. Preserve
    all values exactly and recover the original dtype before median arithmetic.
    """
    source_truth = np.asarray(source_truth)
    indices = np.asarray(data['row_index'])
    widened = np.asarray(data['truth'])
    if source_truth.dtype != np.dtype('float32') or source_truth.ndim != 1:
        raise ValueError('authenticated source labels must be float32')
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or widened.shape != indices.shape or np.any(indices < 0)
            or np.any(indices >= len(source_truth))):
        raise ValueError('invalid development label indices')
    restored = widened.astype(source_truth.dtype)
    if (not np.array_equal(restored.astype(widened.dtype), widened)
            or not np.array_equal(restored, source_truth[indices])):
        raise ValueError('development label conversion is not lossless or source-matched')
    result = dict(data)
    result['truth'] = restored
    return result


def safe_out(out: Path) -> None:
    results = (ROOT/'experiments/results').resolve()
    target = out.resolve()
    if target.is_relative_to(results):
        allowed = results/'dimer_readout_20261215'
        if not target.is_relative_to(allowed):
            raise ValueError('output must be outside legacy results')
        parts = target.relative_to(allowed).parts
        if len(parts) != 1 or not (parts[0] == 'calibration' or parts[0].startswith('calibration_')):
            raise ValueError('output inside results requires a new calibration directory')
    out.mkdir(parents=True,exist_ok=False)


def fit_one(window: np.ndarray, fitter=fit_window) -> dict:
    """Fit only the measured window; failure is explicit and has no target input."""
    try:
        fit = fitter(np.asarray(window,dtype=np.float32).copy())
        success = bool(fit.success and np.isfinite(fit.threshold) and fit.threshold > 0)
        return {'J':float(fit.J), 'k':float(fit.k), 'state_energy':np.asarray(fit.initial_state_energy),
                'fit_raw':float(fit.threshold), 'fit_success':success, 'fit_status':str(fit.status),
                'fit_iterations':int(fit.iterations), 'fit_retries':int(fit.retries)}
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return {'J':np.nan,'k':np.nan,'state_energy':np.full(4,np.nan+0j), 'fit_raw':np.nan,
                'fit_success':False, 'fit_status':f'exception: {exc}', 'fit_iterations':0, 'fit_retries':0}


def final_rows(seed: int, n: int, calibrator: Calibrator, prior: SelectedPrior) -> dict:
    """Generate and fit each row without passing its label to the predictor."""
    windows,counts,labels,fits = [],[],[],[]
    for index in range(n):
        case = generate_case(seed,index)
        windows.append(case.window)
        counts.append(case.counts)
        fits.append(fit_one(case.window))
        labels.append(case.labels)
        if (index+1) % 100 == 0:
            print(f'{seed}: {index+1}/{n}',flush=True)
    d = {'case_id':np.arange(n,dtype=np.int32), 'window':np.asarray(windows,dtype=np.float32),
         'counts':np.asarray(counts,dtype=np.uint16),
         'truth':np.asarray([x.continuous for x in labels]),
         'defined':np.asarray([x.continuous_defined for x in labels],dtype=bool),
         'censored':np.asarray([x.continuous_censored for x in labels],dtype=bool)}
    d['undefined'] = ~d['defined']
    d['early'] = d['defined'] & ~d['censored'] & (d['truth'] <= 20)
    for name in ('J','k','state_energy','fit_raw','fit_success','fit_status','fit_iterations','fit_retries'):
        d[name] = np.asarray([x[name] for x in fits])
    add_predictions(d,calibrator,prior)
    return d


def training_summary(data: dict, cap: float) -> dict:
    out = {}
    for name in ('train','validation'):
        mask = data['split'] == name
        subset = {key:value[mask] for key,value in data.items() if isinstance(value,np.ndarray) and value.shape[:1] == mask.shape}
        out[name] = summarize({0:subset},cap)
    return out


def source_hashes() -> dict:
    return {name:digest(ROOT/name) for name in SOURCES}


def write_artifact(out: Path, model: dict, rows: dict[str, dict], summary: dict, metadata: dict) -> None:
    model_path = out/'model.json'
    model_path.write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    hashes = {}
    for name,data in rows.items():
        path = out/name
        np.savez_compressed(path,**data)
        hashes[name] = digest(path)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    metadata['model_sha256'] = digest(model_path)
    metadata['summary_sha256'] = digest(out/'summary.json')
    metadata['rows_sha256'] = hashes
    metadata['source_sha256'] = source_hashes()
    from src.physics.kondo_bath import bath_rate
    metadata['kondo_bath_file_sha256'] = digest(ROOT/'src/physics/kondo_bath.py')
    metadata['bath_rate_source_sha256'] = hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()
    metadata['environment'] = {'python':platform.python_version(),'numpy':np.__version__,
                               'scipy':scipy.__version__,'torch':torch.__version__}
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')


def develop(input_dir: Path, out: Path) -> None:
    """Use authenticated train rows for calibration, validation only for sigma."""
    from scripts.dimer_calibration_inputs import load_artifact, load_source

    input_manifest, extracted = load_artifact(input_dir)
    source = load_source()
    if digest(source['archive_path']) != input_manifest['source_archive_sha256']:
        raise ValueError('development source archive changed after input validation')
    extracted = restore_native_development_truth(extracted, source['data']['t_decoh_abs'])
    phase = input_manifest['phase']
    train, val = check_development(extracted,phase)
    calibrator = train_calibrator(features(extracted,train),extracted['truth'][train])
    if not (np.isclose(calibrator.train_median,input_manifest['train_median'],rtol=0,atol=1e-6)
            and np.isclose(calibrator.train_max,input_manifest['train_cap'],rtol=0,atol=1e-6)):
        raise ValueError('calibrator scales do not match own training rows')
    prior = select_prior_sigma(calibrator,features(extracted,val),extracted['truth'][val])
    # Copy only frozen input rows and fitted features; no refitting and no train/validation mixing.
    data = {key:np.asarray(value).copy() for key,value in extracted.items()}
    data['defined'] = np.ones(len(data['truth']),dtype=bool)
    data['undefined'] = ~data['defined']
    data['early'] = data['defined'] & ~data['censored'] & (data['truth'] <= 20)
    add_predictions(data,calibrator,prior)
    summary = training_summary(data,calibrator.train_max)
    model = model_document(calibrator,prior)
    metadata = {'schema':'dimer_calibration_study_v1','kind':'training','phase':phase,
        'input_manifest_sha256':digest(input_dir/'manifest.json'),
        'input_fit_archive_sha256':input_manifest['raw_archive_sha256'],
        'source_development_sha256':input_manifest['source_archive_sha256'],
        'historical_source_sha256':input_manifest['historical_archive_sha256'],
        'evidence_manifest_sha256':input_manifest['evidence_manifest_sha256'],
        'labels':'archived grid-interpolated relative coherence crossing; no censor imputation',
        'selection':'bounded 9-knot LAD and median residual on train; prior sigma selected on successful validation fits',
        'bootstrap_seed':BOOTSTRAP_SEED, 'bootstrap_resamples':5000}
    if out.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError('output cannot be inside the input artifact')
    safe_out(out)
    write_artifact(out,model,{'development.npz':data},summary,metadata)


def evaluate(frozen: Path, out: Path) -> None:
    """Apply a verified development model to three prespecified fresh cohorts."""
    training = verify_artifact(frozen)
    if training['manifest']['kind'] != 'training' or training['manifest']['phase'] != 'development':
        raise ValueError('final evaluation requires a verified full-development model')
    model = read_json(frozen/'model.json')
    calibrator,prior = load_model(model)
    reserved = {20261330, 20261331, 20261332, 20261353, 20261360, 20261361, 20261362,
                152651, 152652, 152653}
    if len(set(SEEDS)) != len(SEEDS) or set(SEEDS) & reserved:
        raise ValueError('test seed reuse detected')
    if out.resolve().is_relative_to(frozen.resolve()):
        raise ValueError('output cannot be inside the frozen training artifact')
    safe_out(out)
    rows = {seed:final_rows(seed,N_FINAL,calibrator,prior) for seed in SEEDS}
    validate_ids(rows,SEEDS,N_FINAL)
    summary = summarize(rows,calibrator.train_max)
    metadata = {'schema':'dimer_calibration_study_v1','kind':'final','phase':'final',
        'seeds':list(SEEDS),'n_per_seed':N_FINAL,
        'frozen_training_manifest_sha256':digest(frozen/'manifest.json'),
        'frozen_training_model_sha256':digest(frozen/'model.json'),
        'input_fit_archive_sha256':training['manifest']['input_fit_archive_sha256'],
        'source_development_sha256':training['manifest']['source_development_sha256'],
        'labels':'continuous first relative coherence crossing; censored horizon retained as bound',
        'observation':'20x15 measured prefix, t=0..19, known time=20; 1000 shots per setting',
        'bootstrap_seed':BOOTSTRAP_SEED,'bootstrap_resamples':5000,
        'primary':'piecewise minus prior paired MAE; remaining contrasts descriptive'}
    write_artifact(out,model,{f'seed_{seed}.npz':rows[seed] for seed in SEEDS},summary,metadata)


def _near_equal(a, b) -> bool:
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys() == b.keys() and all(_near_equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a) == len(b) and all(_near_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
        return bool(np.isclose(a,b,rtol=1e-10,atol=1e-10))
    return a == b


def verify_fitted_thresholds(data: dict) -> None:
    """Check every successful raw root against its fitted physical state."""
    from scripts.dimer_calibration_inputs import restored_threshold

    success = data['fit_success']
    for i in np.flatnonzero(success):
        value = restored_threshold(data['J'][i], data['k'][i], data['state_energy'][i])
        if not np.isfinite(value) or not np.isclose(value, data['fit_raw'][i], rtol=0, atol=1e-8):
            raise ValueError(f'fit threshold inconsistent with fitted state at row {i}')


def verify_predictions(data: dict, calibrator: Calibrator, prior: SelectedPrior) -> None:
    verify_fitted_thresholds(data)
    prediction = predict_calibrated(features(data),calibrator,prior)
    for name in METHODS:
        if not np.allclose(data[f'pred_{name}'],getattr(prediction,name),rtol=0,atol=1e-10):
            raise ValueError(f'archived {name} prediction mismatch')
    if (data['fit_success'].dtype != bool or data['fit_fallback'].dtype != bool
            or data['fit_success'].shape != data['fit_raw'].shape
            or not np.array_equal(data['fit_fallback'],~data['fit_success'])):
        raise ValueError('archived fit fallback flag mismatch')
    for name in ('early','undefined'):
        if name not in data or data[name].dtype != bool or data[name].shape != data['truth'].shape:
            raise ValueError(f'archived {name} flag mismatch')


def verify_bath_provenance(manifest: dict) -> None:
    """Allow the authenticated frozen/commit variants with the same bath_rate."""
    from src.physics.kondo_bath import bath_rate

    actual_source = hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()
    if actual_source != manifest['bath_rate_source_sha256']:
        raise ValueError('bath_rate implementation mismatch')
    actual_file = digest(ROOT/'src/physics/kondo_bath.py')
    if actual_file != manifest['kondo_bath_file_sha256']:
        from scripts.dimer_calibration_inputs import load_source
        source = load_source()
        allowed = source.get('allowed_kondo_hashes', set())
        if (not source['verification'].get('manifest_matches_pinned_commit', False)
                or actual_file not in allowed or manifest['kondo_bath_file_sha256'] not in allowed):
            raise ValueError('kondo bath file is not an authenticated variant')


def verify_training_source(data: dict, phase: str, manifest: dict) -> None:
    """Reauthenticate labels, split and window identities from frozen development."""
    from scripts.dimer_calibration_inputs import load_source, split_rows, window_hash

    source = load_source()
    if (digest(source['archive_path']) != manifest['source_development_sha256']
            or digest(source['historical_path']) != manifest['historical_source_sha256']
            or source['manifest_digest'] != manifest['evidence_manifest_sha256']):
        raise ValueError('training source provenance mismatch')
    indices, splits = split_rows(source, phase)
    original = source['data']
    if (not np.array_equal(data['row_index'], indices)
            or not np.array_equal(data['split'], splits)
            or not np.array_equal(data['case_id'], original['trajectory_id'][indices])
            or data['truth'].dtype != original['t_decoh_abs'].dtype
            or not np.array_equal(data['truth'], original['t_decoh_abs'][indices])
            or not np.array_equal(data['censored'], original['censored'][indices])):
        raise ValueError('training split or labels disagree with authenticated source')
    hashes = [window_hash(original['sequences'][i], original['trajectory_id'][i]) for i in indices]
    if not np.array_equal(data['window_sha256'], hashes):
        raise ValueError('training input window identity mismatch')


def verify_artifact(out: Path) -> dict:
    """Recompute predictions and summaries from hashed archives without writes."""
    manifest = read_json(out/'manifest.json')
    if manifest.get('schema') != 'dimer_calibration_study_v1' or manifest.get('kind') not in ('training','final'):
        raise ValueError('unsupported study schema')
    if digest(out/'model.json') != manifest['model_sha256'] or digest(out/'summary.json') != manifest['summary_sha256']:
        raise ValueError('model or summary hash mismatch')
    if set(manifest['source_sha256']) != set(SOURCES) or any(digest(ROOT/name) != value for name,value in manifest['source_sha256'].items()):
        raise ValueError('source hash mismatch')
    verify_bath_provenance(manifest)
    model = read_json(out/'model.json')
    calibrator,prior = load_model(model)
    rows = {}
    for name,expected in manifest['rows_sha256'].items():
        if Path(name).name != name or digest(out/name) != expected:
            raise ValueError(f'row archive hash mismatch: {name}')
        data = load_npz(out/name)
        verify_predictions(data,calibrator,prior)
        rows[name] = data
    if manifest['kind'] == 'training':
        if set(rows) != {'development.npz'}:
            raise ValueError('invalid training archive inventory')
        data = rows['development.npz']
        verify_training_source(data,manifest['phase'],manifest)
        train,val = check_development(data,manifest['phase'])
        if not (calibrator.n_train == int(train.sum()) and calibrator.n_successful == int(data['fit_success'][train].sum())
                and prior.n_validation == int(data['fit_success'][val].sum())
                and np.isclose(calibrator.train_median,np.median(data['truth'][train]),rtol=0,atol=1e-6)
                and np.isclose(calibrator.train_max,data['truth'][train].max(),rtol=0,atol=1e-6)):
            raise ValueError('training membership, cap or median mismatch')
        calculated = training_summary(data,calibrator.train_max)
    else:
        if manifest.get('frozen_training_model_sha256') != manifest['model_sha256']:
            raise ValueError('frozen model hash mismatch')
        if manifest['phase'] != 'final' or manifest['seeds'] != list(SEEDS) or manifest['n_per_seed'] != N_FINAL:
            raise ValueError('invalid final seed design')
        if set(rows) != {f'seed_{seed}.npz' for seed in SEEDS}:
            raise ValueError('invalid final archive inventory')
        by_seed = {seed:rows[f'seed_{seed}.npz'] for seed in SEEDS}
        validate_ids(by_seed,SEEDS,N_FINAL)
        for seed,data in by_seed.items():
            if data['window'].shape != (N_FINAL,20,15) or data['counts'].shape != (N_FINAL,20,9,4):
                raise ValueError('invalid final measurement shapes')
            for i in range(N_FINAL):
                if not np.array_equal(window_from_counts(data['counts'][i]),data['window'][i]):
                    raise ValueError(f'final input/count mismatch: {seed}/{i}')
        calculated = summarize(by_seed,calibrator.train_max)
    saved = read_json(out/'summary.json')
    if not _near_equal(calculated,saved):
        raise ValueError('summary mismatch')
    return {'status':'verified','manifest':manifest,'summary':calculated}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--development',type=Path,help='authenticated pilot or development fit artifact')
    group.add_argument('--frozen',type=Path,help='verified full-development training artifact')
    group.add_argument('--verify',type=Path,help='verify an existing training or final artifact without writes')
    parser.add_argument('--out',type=Path,help='new output directory')
    args = parser.parse_args()
    if args.verify:
        if args.out:
            parser.error('--verify does not write output')
        print(json.dumps(verify_artifact(args.verify),indent=2,allow_nan=False))
    else:
        if args.out is None:
            parser.error('--out is required for training or final evaluation')
        if args.development:
            develop(args.development,args.out)
        else:
            evaluate(args.frozen,args.out)


if __name__ == '__main__':
    main()
