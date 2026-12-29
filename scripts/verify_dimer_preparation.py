#!/usr/bin/env python3
"""Independent read-only verification of the matched preparation study."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
from scipy.special import j0

from scripts.verify_dimer_assumptions import features_from_counts
from scripts.verify_dimer_evidence import (checked_file_hashes, file_hash, load_npz,
                                            paired_bootstrap, provenance_hashes, require)

REPO = Path(__file__).resolve().parents[1]
E_PILOT = REPO/'experiments/results/dimer_readout_20261215/assumptions_pilot'
ARMS = ('nominal','impure')
SEEDS = {'pilot':[152721], 'final':[152771,152772,152773]}
N = {'pilot':12, 'final':200}


def bootstrap(values: list[np.ndarray]) -> dict | None:
    if any(len(x) == 0 for x in values):
        return None
    return paired_bootstrap(values,np.random.default_rng(152779))


def validate_rows(d: dict, n: int, settings: dict) -> np.ndarray:
    """Reconstruct all features and reject hidden input/forecast exclusions."""
    require(np.array_equal(d['case_id'],np.arange(n)) and d['parameters'].shape == (n,5)
            and np.isfinite(d['parameters']).all(), 'identity or parameter shape mismatch')
    p = d['parameters']
    require(np.all((p[:,0]>=.4)&(p[:,0]<=1.2)) and np.all((p[:,1]>=0)&(p[:,1]<=2*np.pi))
            and np.allclose(p[:,2],j0(p[:,1])**2,rtol=0,atol=1e-12)
            and np.all((p[:,3]>=0)&(p[:,3]<=.3)) and np.all((p[:,4]>=.5)&(p[:,4]<=2)),
            'invalid parameter distribution')
    # The independent E helper handles a 3-arm array; duplicate one arm for this calculation.
    raw = d['counts']
    require(raw.shape == (n,2,20,9,4), 'count shape mismatch')
    expanded = np.concatenate((raw,raw[:,:1]),axis=1)
    reconstructed = features_from_counts(expanded)[:,:2]
    require(d['window'].dtype == np.float32 and np.array_equal(reconstructed,d['window']), 'features differ from raw counts')
    truth = d['continuous']
    defined,censored,early = (d[k] for k in ('continuous_defined','continuous_censored','continuous_early'))
    require(truth.shape == (n,2) and all(x.shape == (n,2) and x.dtype == bool for x in (defined,censored,early))
            and not np.any(censored & ~defined) and np.isfinite(truth[defined]).all()
            and np.isnan(truth[~defined]).all() and np.all((truth[defined]>=0)&(truth[defined]<=800))
            and np.all(truth[censored] == 800) and np.array_equal(early,defined & ~censored & (truth<=20)),
            'invalid continuous labels or flags')
    require(np.array_equal(defined[:,0],defined[:,1]) and np.array_equal(censored[:,0],censored[:,1])
            and np.allclose(truth[:,0],truth[:,1],rtol=0,atol=1e-8,equal_nan=True), 'preparation label invariance failed')
    median,cap = settings['large3200']['median'],settings['large3200']['cap']
    for prefix in ('fit','prep'):
        success, fallback = d[f'{prefix}_success'],d[f'{prefix}_fallback']
        require(success.shape == (n,2) and success.dtype == bool and fallback.dtype == bool
                and np.array_equal(fallback,~success), f'{prefix} fit flags invalid')
        status = d[f'{prefix}_status']
        require(status.shape == (n,2) and status.dtype.kind == 'U'
                and np.array_equal(status == 'converged',success), f'{prefix} fit status invalid')
        for name in ('J','k','seconds','iterations','retries'):
            require(d[f'{prefix}_{name}'].shape == (n,2), f'{prefix} field shape invalid')
        require(np.isfinite(d[f'{prefix}_J'][success]).all() and np.isfinite(d[f'{prefix}_k'][success]).all()
                and np.all((d[f'{prefix}_J'][success]>=.4)&(d[f'{prefix}_J'][success]<=1.2))
                and np.all((d[f'{prefix}_k'][success]>=0)&(d[f'{prefix}_k'][success]<=1))
                and np.isfinite(d[f'{prefix}_seconds']).all() and np.all(d[f'{prefix}_seconds']>=0)
                and np.all(d[f'{prefix}_iterations']>=0) and np.all(d[f'{prefix}_retries']>=0), 'fit feasibility/timing invalid')
        threshold = d['prep_threshold'] if prefix == 'prep' else d['fit_raw']
        raw_fit = d['prep_raw'] if prefix == 'prep' else d['window_fit_raw']
        capped = d['prep_capped'] if prefix == 'prep' else d['window_fit']
        expected = np.where(success,threshold,median)
        require(np.isfinite(expected).all() and np.all(expected[success] > 0)
                and np.allclose(raw_fit,expected,rtol=0,atol=1e-10)
                and np.allclose(capped,np.clip(expected,20,cap),rtol=0,atol=1e-10), 'fit fallback/cap mismatch')
    eps = d['prep_epsilon']
    success = d['prep_success']
    require(eps.shape == (n,2) and np.isfinite(eps[success]).all()
            and np.all((eps[success]>=0)&(eps[success]<=.5)), 'invalid fitted impurity')
    for name in ('window_fit','prep_capped','physics_large','median_large'):
        x = d[name]
        require(x.shape == (n,2) and np.isfinite(x).all() and np.all((x>=20)&(x<=cap)), f'invalid {name}')
    for name in ('large3200','control480'):
        x = d[name]
        require(x.shape == (n,2,3) and np.isfinite(x).all()
                and np.all((x>=20)&(x<=settings[name]['cap'])), f'invalid {name}')
    return np.all(defined & ~censored,axis=1)


def independent_contrasts(rows: dict[int,dict], saved: dict) -> dict:
    """Recompute every stored whole-pair contrast with common cohort RNG."""
    losses, coverage = [],{}
    for seed,d in rows.items():
        mask = np.all(d['continuous_defined'] & ~d['continuous_censored'],axis=1)
        y = d['continuous'][mask]
        network = d['large3200'][mask]
        loss = {'nuisance':np.abs(d['prep_capped'][mask]-y),
                'pure':np.abs(d['window_fit'][mask]-y),
                'network_individual_mean':np.mean(np.abs(network-y[...,None]),axis=-1),
                'network_ensemble':np.abs(network.mean(axis=-1)-y)}
        losses.append(loss)
        record = saved['coverage'][str(seed)]
        require(record['n'] == len(mask) and record['paired_n'] == mask.sum()
                and record['excluded'] == (~mask).sum(), f'{seed} matched mask mismatch')
        coverage[str(seed)] = {'n':len(mask),'paired_n':int(mask.sum()),'excluded':int((~mask).sum())}
    requested = {}
    for i,arm in enumerate(ARMS):
        for a,b in [('nuisance','network_individual_mean'),('nuisance','pure'),
                    ('nuisance','network_ensemble'),('pure','network_individual_mean')]:
            requested[f'{arm}/{a}_minus_{b}'] = [x[a][:,i]-x[b][:,i] for x in losses]
    requested['impure_minus_nominal_change_in_nuisance_minus_pure'] = [
        (x['nuisance'][:,1]-x['pure'][:,1])-(x['nuisance'][:,0]-x['pure'][:,0]) for x in losses]
    result = {}
    require(set(requested) == set(saved['paired']), 'paired comparison inventory mismatch')
    for name,groups in requested.items():
        original = saved['paired'][name]
        if any(len(x) == 0 for x in groups):
            require(original is None, f'missing-data comparison mismatch: {name}')
            result[name] = None
            continue
        value = bootstrap(groups)
        require(original['n'] == value['n'] and original['stratum_sizes'] == value['stratum_sizes']
                and np.isclose(original['estimate'],value['estimate'],atol=1e-10,rtol=1e-10)
                and np.allclose(original['interval'],value['interval'],atol=1e-10,rtol=1e-10),
                f'paired estimate mismatch: {name}')
        result[name] = value
    return {'coverage':coverage,'paired':result}


def signs(values: np.ndarray) -> dict:
    return {'positive':int((values>0).sum()), 'negative':int((values<0).sum()), 'zero':int((values==0).sum())}


def mechanism(rows: dict[int,dict]) -> dict:
    """Report fit-parameter errors, conditional on successful relevant fits."""
    report = {}
    for ai,arm in enumerate(ARMS):
        grouped = {'fit_k':[],'prep_k':[],'epsilon':[],'paired_abs_k_improvement':[]}
        per_seed = {}
        for seed,d in rows.items():
            true_k = d['parameters'][:,2]
            old,new = d['fit_success'][:,ai],d['prep_success'][:,ai]
            k_old = d['fit_k'][old,ai]-true_k[old]
            k_new = d['prep_k'][new,ai]-true_k[new]
            eps = d['prep_epsilon'][new,ai]-(.1 if arm == 'impure' else 0.)
            both = old & new
            gain = np.abs(d['fit_k'][both,ai]-true_k[both])-np.abs(d['prep_k'][both,ai]-true_k[both])
            values = {'fit_k':k_old,'prep_k':k_new,'epsilon':eps,'paired_abs_k_improvement':gain}
            per_seed[str(seed)] = {}
            for name,x in values.items():
                grouped[name].append(x)
                per_seed[str(seed)][name] = {'n':len(x),'bias':float(x.mean()) if len(x) else None,
                                             'mae':float(np.abs(x).mean()) if len(x) else None,'signs':signs(x)}
        aggregate = {}
        for name,groups in grouped.items():
            nonempty = [x for x in groups if len(x)]
            combined = np.concatenate(nonempty) if nonempty else np.array([])
            aggregate[name] = {'n':len(combined),'equal_cohort_mean':float(np.mean([x.mean() for x in nonempty])) if nonempty else None,
                               'equal_cohort_mean_absolute':float(np.mean([np.abs(x).mean() for x in nonempty])) if nonempty else None,
                               'signs':signs(combined),'paired_interval':bootstrap(groups)}
        report[arm] = {'per_seed':per_seed,'aggregate':aggregate}
    return report


def verify_sample(rows: dict[int,dict], settings: dict) -> dict:
    """Replay first and last matched pair using only their measured windows."""
    from scripts.dimer_window_challenge import load_frozen
    from src.evaluation.dimer_window_fit import fit_window
    from src.evaluation.dimer_preparation_fit import fit_window as fit_preparation

    frozen = load_frozen()  # Authenticates before checkpoint deserialization.
    checked = 0
    max_error = 0.
    for seed,d in rows.items():
        for index in (0,len(d['case_id'])-1):
            for ai,arm in enumerate(ARMS):
                x = d['window'][index,ai].copy()
                for prefix,fitter in [('fit',fit_window),('prep',fit_preparation)]:
                    try:
                        fit = fitter(x.copy())
                        success = bool(fit.success and np.isfinite(fit.threshold) and fit.threshold > 0)
                        status = str(fit.status)
                        raw = fit.threshold if success else settings['large3200']['median']
                        if success:
                            for name, value in [('J',fit.J),('k',fit.k)]:
                                require(np.isclose(value,d[f'{prefix}_{name}'][index,ai],rtol=1e-6,atol=1e-6),
                                        f'sample {prefix} {name} mismatch')
                            if prefix == 'prep':
                                require(np.isclose(fit.impurity,d['prep_epsilon'][index,ai],rtol=1e-6,atol=1e-6),
                                        'sample impurity mismatch')
                    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:
                        success,status,raw = False,f'exception: {exc}',settings['large3200']['median']
                    require(success == d[f'{prefix}_success'][index,ai] and status == d[f'{prefix}_status'][index,ai],
                            f'sample {prefix} status mismatch')
                    key = 'window_fit' if prefix == 'fit' else 'prep_capped'
                    prediction = float(np.clip(raw,20,settings['large3200']['cap']))
                    err = abs(prediction-d[key][index,ai])
                    require(err <= 1e-5, f'sample {prefix} prediction mismatch')
                    max_error = max(max_error,float(err))
                for family in ('large3200','control480'):
                    prediction = np.clip(np.asarray([m.predict(x.copy(),20.,1.).t_decoh_predicted
                                                      for m in frozen['models'][family]]),20,settings[family]['cap'])
                    err = float(np.max(np.abs(prediction-d[family][index,ai])))
                    require(err <= 1e-6, f'sample {family} mismatch')
                    max_error = max(max_error,err)
                slope,_ = frozen['physical_prediction'](x[None,...],np.array([20.]),settings['large3200']['selected'])
                require(np.allclose(slope,d['physics_large'][index,ai],rtol=0,atol=1e-6), 'sample slope mismatch')
                checked += 1
    return {'matched_pairs':checked//2,'arm_windows':checked,'max_abs_prediction_error':max_error,
            'checkpoint_note':'Authenticated checkpoints were deserialized only for sampled replay.'}


def verify(root: Path) -> dict:
    manifest = json.loads((root/'manifest.json').read_text())
    summary_path = root/'summary.json'
    phase = manifest['phase']
    require(phase in SEEDS and manifest['schema'] == 'dimer_preparation_study_v1'
            and manifest['seeds'] == SEEDS[phase] and manifest['n_per_seed'] == N[phase]
            and manifest['arms'] == list(ARMS) and manifest['bootstrap_seed'] == 152779
            and manifest['bootstrap_resamples'] == 5000 and manifest['model_seeds'] == [20261350,20261351,20261352],
            'unexpected study design')
    require(file_hash(summary_path) == manifest['summary_sha256'], 'summary hash mismatch')
    require(set(manifest['raw_sha256']) == {f'seed_{seed}.npz' for seed in SEEDS[phase]}, 'archive inventory mismatch')
    checked_file_hashes(root,manifest['raw_sha256'])
    expected_sources = {'scripts/dimer_preparation_study.py', 'src/evaluation/dimer_preparation_fit.py',
                        'src/evaluation/dimer_window_fit.py', 'src/evaluation/dimer_stress.py',
                        'src/evaluation/dimer_prefix.py', 'src/physics/dimer_modes.py',
                        'src/physics/dimer_exposure.py', 'scripts/dimer_window_challenge.py',
                        'scripts/replay_frozen_predictions.py', 'scripts/verify_dimer_evidence.py'}
    require(set(manifest['source_sha256']) == expected_sources, 'source hash inventory mismatch')
    sources = provenance_hashes(REPO,manifest['source_sha256'])
    frozen_root = REPO/'experiments/results/kondo_initial_size_20261213'
    checkpoint_names = {f'models/{arm}_{seed}{extension}' for arm in ('large3200','control480')
                        for seed in manifest['model_seeds'] for extension in ('.pt','_kind.json')}
    require(set(manifest['checkpoint_sha256']) == checkpoint_names, 'checkpoint inventory mismatch')
    checkpoints = provenance_hashes(frozen_root,manifest['checkpoint_sha256'])
    require(not sources['changed'] and not sources['missing'], 'source hash drift')
    require(not checkpoints['changed'] and not checkpoints['missing'] and len(manifest['checkpoint_sha256']) == 12,
            'checkpoint hash drift/inventory mismatch')
    from src.physics.kondo_bath import bath_rate
    require(hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest() == manifest['bath_rate_source_sha256'],
            'bath_rate implementation drift')
    actual_bath = file_hash(REPO/'src/physics/kondo_bath.py')
    if actual_bath != manifest['kondo_bath_file_sha256']:
        from scripts.dimer_calibration_inputs import load_source
        context = load_source()
        allowed = context.get('allowed_kondo_hashes',set())
        require(context['verification']['manifest_matches_pinned_commit'] and actual_bath in allowed
                and manifest['kondo_bath_file_sha256'] in allowed, 'bath file provenance drift')
    from scripts.replay_frozen_predictions import STUDIES, archive, preflight
    source,design,evidence,_ = preflight(STUDIES[1])
    require(file_hash(source/'evidence_manifest.json') == manifest['evidence_manifest_sha256'], 'frozen manifest drift')
    require(all(evidence.get(name) == digest for name,digest in manifest['checkpoint_sha256'].items()), 'unanchored checkpoints')
    development = archive(source,evidence,'development.npz')
    selection = json.loads((source/'physical_selection.json').read_text())
    metadata = json.loads(str(development['metadata']))
    settings = manifest['settings']
    for family,idx in [('large3200',development['train_idx']),
                       ('control480',np.asarray(metadata['control_train_indices']))]:
        y = development['t_decoh_abs'][idx]
        require(np.isclose(settings[family]['median'],np.median(y),rtol=0,atol=1e-6)
                and np.isclose(settings[family]['cap'],y.max(),rtol=0,atol=1e-6)
                and settings[family]['selected'] == selection[family]['selected'], 'train cap, median or selection drift')
    if phase == 'pilot':
        pilot = manifest['pilot_provenance']
        require(file_hash(E_PILOT/'manifest.json') == pilot['pilot_manifest_sha256'], 'E pilot manifest drift')
        checked_file_hashes(E_PILOT,pilot['pilot_raw_sha256'])
    summary = json.loads(summary_path.read_text())
    rows = {}
    for seed in SEEDS[phase]:
        d = load_npz(root/f'seed_{seed}.npz')
        validate_rows(d,N[phase],settings)
        if phase == 'pilot':
            old = load_npz(E_PILOT/f'seed_{seed}.npz')
            for key in ('counts','window','continuous','continuous_censored','continuous_defined','continuous_early'):
                require(np.array_equal(d[key],old[key][:,:2],equal_nan=True), f'E pilot input mismatch: {key}')
            for key in ('case_id','parameters'):
                require(np.array_equal(d[key],old[key],equal_nan=True), f'E pilot identity mismatch: {key}')
        rows[seed] = d
    contrasts = independent_contrasts(rows,summary)
    parameter_diagnostics = mechanism(rows)
    sample = verify_sample(rows,settings)
    return {'status':'verified','phase':phase,'sources':sources,'checkpoints':checkpoints,
            'contrasts':contrasts,'mechanism':parameter_diagnostics,'sample_replay':sample,
            'limitations':['Parameter-error summaries are conditional on successful fits; paired k-improvement uses both fits successful.',
                           'All paired outcome contrasts retain failed-fit median fallbacks and early cases, excluding only undefined or censored matched pairs.',
                           'Pilot reuses previously observed E cases; it is not new independent evidence.']}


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
        except (ValueError,KeyError,OSError,TypeError) as exc:
            report = {'status':'failed','error':str(exc)}
        out.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if report['status'] != 'verified':
        parser.exit(1,'verification failed; see report\n')


if __name__ == '__main__':
    main()
