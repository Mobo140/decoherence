#!/usr/bin/env python3
"""Calibrated paired readout study for depolarized-pure dimer states.

Pilot and final phases require a new output directory; --verify reads an
existing artifact and recomputes all numerical summaries without writes.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from scripts.verify_dimer_evidence import paired_bootstrap
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells, pure_coordinates
from src.evaluation.dimer_preparation_readout import (estimate_depolarized,
    estimate_known_depolarization, four_setting_cells)
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time

ROOT = Path(__file__).resolve().parents[1]
JS = (.4,.8,1.2)
KS = (0.,.5,1.)
LEVELS = (0.,.1,.3)
BUDGETS = (6300,63000)
DESIGNS = ('three','four','seven','nine')
METHODS = ('three_pure','three_known','four','seven','nine')
PAIRS = (('four','three_pure'),('four','seven'),('four','nine'),
         ('four','three_known'),('seven','nine'))
SEEDS = {'pilot':(152791,), 'final':(152801,152802,152803)}
N_PER_STRATUM = {'pilot':12, 'final':96}
CONTROL_SEED, CONTROL_N = 152790, 2048
BOOTSTRAP_SEED = 152809
SOURCES = ('scripts/dimer_preparation_readout.py','src/evaluation/dimer_preparation_readout.py',
           'src/evaluation/dimer_measurements.py','src/physics/dimer_modes.py',
           'scripts/verify_dimer_evidence.py')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def rng_for(seed: int, *tags: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed,spawn_key=tags))


def pure_vectors(seed: int, j: int, k: int, n: int, training: bool = False) -> np.ndarray:
    """Haar vectors keyed separately for control and evaluation strata."""
    rng = rng_for(seed,10 if training else 11,j,k)
    v = rng.standard_normal((n,4)) + 1j*rng.standard_normal((n,4))
    return v/np.linalg.norm(v,axis=1,keepdims=True)


def states(vectors: np.ndarray, e: float) -> np.ndarray:
    pure = vectors[..., :,None]*vectors[...,None,:].conj()
    return (1-e)*pure + e*np.eye(4)/4


def truth_times(rho: np.ndarray, rates) -> np.ndarray:
    energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
    values = np.asarray(threshold_time(coherence_coordinates(energy),rates))
    if not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError('undefined target; no row is replaced or excluded')
    return values


def estimate_times(coords: np.ndarray, rates, median: float) -> tuple[np.ndarray,np.ndarray]:
    valid = np.isfinite(coords).all(axis=-1) & (np.max(np.abs(coords),axis=-1)>1e-12)
    result = np.full(len(coords),median,dtype=float)
    if np.any(valid):
        idx = np.flatnonzero(valid)
        roots = threshold_time(coords[valid],rates)
        good = np.isfinite(roots) & (roots>0)
        result[idx[good]] = roots[good]
        valid[idx[~good]] = False
    return result,~valid


def design_maps(rates) -> dict:
    return {'three':build_measurement_map(rates,protocol_cells('three')),
            'four':build_measurement_map(rates,four_setting_cells()),
            'seven':build_measurement_map(rates,protocol_cells('seven')),
            'nine':build_measurement_map(rates,protocol_cells('nine'))}


def predictions(counts: dict, rates, e: float, median: float, maps: dict) -> tuple[dict,dict,object]:
    """Only the oracle comparator receives known e; all other methods see counts."""
    estimate = estimate_depolarized(counts['four'])
    coords = {'three_pure':pure_coordinates(counts['three']),
              'three_known':estimate_known_depolarization(counts['three'],e).coords,
              'four':estimate.coords,
              'seven':maps['seven'].estimate(counts['seven'],method='gls'),
              'nine':maps['nine'].estimate(counts['nine'],method='gls')}
    values, flags = {},{}
    for name in METHODS:
        values[name],flags[name] = estimate_times(coords[name],rates,median)
    return values,flags,estimate


def noiseless_check(rho: np.ndarray, truth: np.ndarray, e: float, rates, maps: dict) -> dict:
    """Assert full-row exact-limit recovery without treating an oracle as deployable."""
    counts = {name:maps[name].probabilities(rho)*6300 for name in DESIGNS}
    values,flags,estimate = predictions(counts,rates,e,0.,maps)
    epsilon_error = np.abs(estimate.e_raw-e)
    if not np.isfinite(epsilon_error).all() or np.max(epsilon_error,initial=0)>1e-7:
        raise ValueError(f'noiseless impurity recovery failed for e={e}')
    errors = {'epsilon':epsilon_error}
    for name in METHODS:
        if name == 'three_pure' and e != 0:
            errors[name] = np.full(len(rho),np.nan)
            continue
        error = np.abs(values[name]-truth)
        if np.any(flags[name]) or not np.isfinite(error).all() or np.max(error,initial=0)>1e-7:
            raise ValueError(f'noiseless recovery failed for {name}, e={e}')
        errors[name] = error
    return errors


def control_sample() -> dict:
    values = []
    for j,J in enumerate(JS):
        for k,K in enumerate(KS):
            v = pure_vectors(CONTROL_SEED,j,k,CONTROL_N,training=True)
            values.append(truth_times(states(v,0.),dimer_rates(J,.1,.2,K)))
    truth = np.asarray(values)
    return {'strata':np.asarray([(j,k) for j in range(3) for k in range(3)],dtype=np.int8),
            'truth':truth,'median':np.median(truth,axis=1)}


def generate_seed(seed: int, n: int, control: dict) -> dict:
    data = {'strata':[],'state_index':[],'pure_states':[],'truth':[]}
    for name in METHODS + ('epsilon',):
        data[f'noiseless_error_{name}'] = []
    for budget in BUDGETS:
        for name in DESIGNS:
            data[f'counts_b{budget}_{name}'] = []
        for name in METHODS:
            data[f'prediction_b{budget}_{name}'] = []
            data[f'fallback_b{budget}_{name}'] = []
        data[f'epsilon_raw_b{budget}'] = []
        data[f'epsilon_hat_b{budget}'] = []
    for j,J in enumerate(JS):
        for k,K in enumerate(KS):
            vectors = pure_vectors(seed,j,k,n)
            rates = dimer_rates(J,.1,.2,K)
            maps = design_maps(rates)
            median = float(control['median'][j*3+k])
            targets,checks = [],[]
            budget_counts = {b:{name:[] for name in DESIGNS} for b in BUDGETS}
            budget_preds = {b:{name:[] for name in METHODS} for b in BUDGETS}
            budget_flags = {b:{name:[] for name in METHODS} for b in BUDGETS}
            eps_raw = {b:[] for b in BUDGETS}
            eps_hat = {b:[] for b in BUDGETS}
            for ei,e in enumerate(LEVELS):
                rho = states(vectors,e)
                truth = truth_times(rho,rates)
                if targets and not np.allclose(truth,targets[0],rtol=0,atol=1e-8):
                    raise ValueError('relative threshold changed with preparation level')
                targets.append(truth)
                checks.append(noiseless_check(rho,truth,e,rates,maps))
                for bi,budget in enumerate(BUDGETS):
                    counts = {}
                    for di,name in enumerate(DESIGNS):
                        cells = len(maps[name].cells)
                        if budget % cells:
                            raise ValueError('budget must divide all cells exactly')
                        rng = rng_for(seed,21,j,k,ei,di,bi)
                        counts[name] = maps[name].sample_counts(rho,budget//cells,rng).astype(np.uint32)
                        budget_counts[budget][name].append(counts[name])
                    values,flags,estimate = predictions(counts,rates,e,median,maps)
                    for name in METHODS:
                        budget_preds[budget][name].append(values[name])
                        budget_flags[budget][name].append(flags[name])
                    eps_raw[budget].append(estimate.e_raw)
                    eps_hat[budget].append(estimate.e_hat)
            data['strata'].append(np.tile([j,k],(n,1)))
            data['state_index'].append(np.arange(n))
            data['pure_states'].append(vectors)
            data['truth'].append(np.stack(targets,axis=1))
            for name in METHODS + ('epsilon',):
                data[f'noiseless_error_{name}'].append(np.stack([c[name] for c in checks],axis=1))
            for budget in BUDGETS:
                for name in DESIGNS:
                    data[f'counts_b{budget}_{name}'].append(np.stack(budget_counts[budget][name],axis=1))
                for name in METHODS:
                    data[f'prediction_b{budget}_{name}'].append(np.stack(budget_preds[budget][name],axis=1))
                    data[f'fallback_b{budget}_{name}'].append(np.stack(budget_flags[budget][name],axis=1))
                data[f'epsilon_raw_b{budget}'].append(np.stack(eps_raw[budget],axis=1))
                data[f'epsilon_hat_b{budget}'].append(np.stack(eps_hat[budget],axis=1))
    return {key:np.concatenate(value) for key,value in data.items()}


def summarize(rows: dict[int,dict]) -> dict:
    """Paired whole-base-state contrasts within seed/J/k strata."""
    result = {'budgets':{}}
    for budget in BUDGETS:
        entry = {'levels':{}}
        for ei,e in enumerate(LEVELS):
            strata = []
            for seed,d in rows.items():
                for j in range(3):
                    for k in range(3):
                        mask = np.all(d['strata']==[j,k],axis=1)
                        truth = d['truth'][mask,ei]
                        errors = {name:np.abs(d[f'prediction_b{budget}_{name}'][mask,ei]-truth)
                                  for name in METHODS}
                        strata.append((seed,mask,truth,errors,d))
            level = {'methods':{},'paired':{},'epsilon':{}}
            for name in METHODS:
                observed = np.concatenate([d[f'prediction_b{budget}_{name}'][mask,ei]-truth
                                           for _,mask,truth,_,d in strata])
                flags = np.concatenate([d[f'fallback_b{budget}_{name}'][mask,ei]
                                        for _,mask,_,_,d in strata])
                level['methods'][name] = {'n':len(observed),'mae':float(np.abs(observed).mean()),
                    'bias':float(observed.mean()),'fallbacks':int(flags.sum())}
            raw = np.concatenate([d[f'epsilon_raw_b{budget}'][mask,ei] for _,mask,_,_,d in strata])
            hat = np.concatenate([d[f'epsilon_hat_b{budget}'][mask,ei] for _,mask,_,_,d in strata])
            level['epsilon'] = {'n':len(raw),'raw_bias':float(np.mean(raw-e)),
                'raw_mae':float(np.mean(np.abs(raw-e))),'clipped_bias':float(np.mean(hat-e)),
                'clipped_mae':float(np.mean(np.abs(hat-e))),
                'raw_below_zero':int(np.count_nonzero(raw<0)), 'raw_above_half':int(np.count_nonzero(raw>.5)),
                'clipped_at_zero':int(np.count_nonzero(hat==0)), 'clipped_at_half':int(np.count_nonzero(hat==.5))}
            for a,b in PAIRS:
                delta = [errors[a]-errors[b] for _,_,_,errors,_ in strata]
                level['paired'][f'{a}_minus_{b}'] = paired_bootstrap(delta,np.random.default_rng(BOOTSTRAP_SEED))
            entry['levels'][str(e)] = level
        interaction = []
        for seed,d in rows.items():
            for j in range(3):
                for k in range(3):
                    mask = np.all(d['strata']==[j,k],axis=1)
                    y = d['truth'][mask]
                    four = np.abs(d[f'prediction_b{budget}_four'][mask]-y)
                    pure = np.abs(d[f'prediction_b{budget}_three_pure'][mask]-y)
                    interaction.append((four[:,1]-pure[:,1])-(four[:,0]-pure[:,0]))
        entry['interaction_0.1_minus_0'] = {'four_minus_three_pure':paired_bootstrap(
            interaction,np.random.default_rng(BOOTSTRAP_SEED))}
        result['budgets'][str(budget)] = entry
    result['primary'] = '63000/0.1/four_minus_three_pure'
    result['estimand'] = 'equal mean of whole-base-state losses within seed/J/k strata; paired across levels and methods'
    return result


def safe_out(path: Path) -> None:
    target = path.resolve()
    results = (ROOT/'experiments/results').resolve()
    if target.is_relative_to(results):
        allowed = results/'dimer_readout_20261215'
        if not target.is_relative_to(allowed):
            raise ValueError('output must be outside legacy results')
        parts = target.relative_to(allowed).parts
        if len(parts) != 1 or not parts[0].startswith('preparation_readout_'):
            raise ValueError('results output must be a new preparation_readout directory')
    path.mkdir(parents=True,exist_ok=False)


def run(phase: str, out: Path) -> None:
    from src.physics.kondo_bath import bath_rate
    if phase not in SEEDS or len(set(SEEDS[phase])) != len(SEEDS[phase]) or CONTROL_SEED in SEEDS[phase]:
        raise ValueError('invalid phase or reused seed')
    if set(SEEDS['pilot']) & set(SEEDS['final']):
        raise ValueError('pilot and final seeds overlap')
    safe_out(out)
    control = control_sample()
    np.savez_compressed(out/'control.npz',**control)
    rows = {}
    for seed in SEEDS[phase]:
        print(f'seed {seed}: evaluating',flush=True)
        rows[seed] = generate_seed(seed,N_PER_STRATUM[phase],control)
        np.savez_compressed(out/f'seed_{seed}.npz',**rows[seed])
    (out/'summary.json').write_text(json.dumps(summarize(rows),indent=2,allow_nan=False)+'\n')
    names = ['control.npz']+[f'seed_{s}.npz' for s in SEEDS[phase]]
    manifest = {'schema':'dimer_preparation_readout_v1','phase':phase,'seeds':list(SEEDS[phase]),
        'n_per_stratum':N_PER_STRATUM[phase],'control_seed':CONTROL_SEED,'control_n_per_stratum':CONTROL_N,
        'J':list(JS),'k':list(KS),'g':.1,'theta':.2,'eta':1.,'levels':list(LEVELS),
        'budgets':list(BUDGETS),'designs':list(DESIGNS),'methods':list(METHODS),
        'outcomes':['++','+-','-+','--'],'cells':{'three':['XX','YY','ZZ'],
        'four':['XX','YY','ZZ','UV'],'seven':['XY','YX','YZ','ZY','ZX','XZ','UV'],
        'nine':[a+b for a in 'XYZ' for b in 'XYZ']},
        'shot_stream':'seed, tag 21, J index, k index, preparation index, design index, budget index',
        'control':'independent pure-state training medians per J,k; no replacement for undefined target',
        'bootstrap_seed':BOOTSTRAP_SEED,'bootstrap_resamples':5000,
        'source_sha256':{name:digest(ROOT/name) for name in SOURCES},
        'kondo_bath_file_sha256':digest(ROOT/'src/physics/kondo_bath.py'),
        'bath_rate_source_sha256':hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest(),
        'raw_sha256':{name:digest(out/name) for name in names},'summary_sha256':digest(out/'summary.json'),
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},
        'primary':'63000/0.1/four_minus_three_pure',
        'scope':'calibrated J,k; same pure state across known preparation levels; three_known is oracle only'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')


def _near_equal(a,b) -> bool:
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys() == b.keys() and all(_near_equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a) == len(b) and all(_near_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
        return bool(np.isclose(a,b,rtol=1e-10,atol=1e-10))
    return a == b


def verify(path: Path) -> dict:
    """Check every archived state, target, shot table, forecast and summary."""
    from src.physics.kondo_bath import bath_rate
    manifest = json.loads((path/'manifest.json').read_text())
    phase = manifest['phase']
    if (manifest.get('schema') != 'dimer_preparation_readout_v1' or phase not in SEEDS
            or manifest['seeds'] != list(SEEDS[phase]) or manifest['n_per_stratum'] != N_PER_STRATUM[phase]
            or manifest['control_seed'] != CONTROL_SEED or manifest['control_n_per_stratum'] != CONTROL_N
            or manifest['J'] != list(JS) or manifest['k'] != list(KS) or manifest['levels'] != list(LEVELS)
            or manifest['budgets'] != list(BUDGETS) or manifest['designs'] != list(DESIGNS)
            or manifest['methods'] != list(METHODS) or manifest['bootstrap_seed'] != BOOTSTRAP_SEED
            or manifest['bootstrap_resamples'] != 5000 or manifest['eta'] != 1.
            or manifest['g'] != .1 or manifest['theta'] != .2
            or manifest['outcomes'] != ['++','+-','-+','--']
            or manifest['primary'] != '63000/0.1/four_minus_three_pure'):
        raise ValueError('study design mismatch')
    expected_cells = {'three':['XX','YY','ZZ'], 'four':['XX','YY','ZZ','UV'],
                      'seven':['XY','YX','YZ','ZY','ZX','XZ','UV'],
                      'nine':[a+b for a in 'XYZ' for b in 'XYZ']}
    if manifest['cells'] != expected_cells:
        raise ValueError('measurement cell order mismatch')
    if set(manifest['source_sha256']) != set(SOURCES):
        raise ValueError('source inventory mismatch')
    for name,value in manifest['source_sha256'].items():
        if digest(ROOT/name) != value:
            raise ValueError(f'source drift: {name}')
    if hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest() != manifest['bath_rate_source_sha256']:
        raise ValueError('bath_rate source drift')
    actual_bath = digest(ROOT/'src/physics/kondo_bath.py')
    if actual_bath != manifest['kondo_bath_file_sha256']:
        from scripts.dimer_calibration_inputs import load_source
        context = load_source()
        allowed = context.get('allowed_kondo_hashes',set())
        if (not context['verification'].get('manifest_matches_pinned_commit',False)
                or actual_bath not in allowed or manifest['kondo_bath_file_sha256'] not in allowed):
            raise ValueError('bath file is not an authenticated variant')
    expected_names = {'control.npz',*[f'seed_{s}.npz' for s in SEEDS[phase]]}
    if set(manifest['raw_sha256']) != expected_names or digest(path/'summary.json') != manifest['summary_sha256']:
        raise ValueError('archive inventory or summary hash mismatch')
    for name,value in manifest['raw_sha256'].items():
        if digest(path/name) != value:
            raise ValueError(f'archive hash mismatch: {name}')
    with np.load(path/'control.npz',allow_pickle=False) as archive:
        control = {key:archive[key] for key in archive.files}
    expected_control = control_sample()
    for key in ('strata','truth','median'):
        if control[key].shape != expected_control[key].shape or not np.allclose(
                control[key],expected_control[key],rtol=0,atol=1e-8):
            raise ValueError(f'control mismatch: {key}')
    rows = {}
    n = N_PER_STRATUM[phase]
    strata = np.array([(j,k) for j in range(3) for k in range(3)])
    max_forecast_error = max_truth_error = 0.
    for seed in SEEDS[phase]:
        with np.load(path/f'seed_{seed}.npz',allow_pickle=False) as archive:
            d = {key:archive[key] for key in archive.files}
        if (not np.array_equal(d['strata'],np.repeat(strata,n,axis=0))
                or not np.array_equal(d['state_index'],np.tile(np.arange(n),9))
                or d['pure_states'].shape != (9*n,4) or d['truth'].shape != (9*n,3)
                or not np.isfinite(d['pure_states']).all() or not np.isfinite(d['truth']).all()):
            raise ValueError(f'{seed}: invalid identities, states or truth')
        for si,(j,k) in enumerate(strata):
            sl = slice(si*n,(si+1)*n)
            vectors = d['pure_states'][sl]
            regenerated = pure_vectors(seed,int(j),int(k),n)
            if (not np.allclose(vectors,regenerated,rtol=0,atol=1e-14)
                    or not np.allclose(np.linalg.norm(vectors,axis=1),1,rtol=0,atol=1e-12)):
                raise ValueError('pure-state seed replay mismatch')
            rates = dimer_rates(JS[j],.1,.2,KS[k])
            maps = design_maps(rates)
            median = float(control['median'][si])
            for ei,e in enumerate(LEVELS):
                rho = states(vectors,e)
                truth = truth_times(rho,rates)
                max_truth_error = max(max_truth_error,float(np.max(np.abs(truth-d['truth'][sl,ei]))))
                if (not np.allclose(truth,d['truth'][sl,ei],rtol=0,atol=1e-8)
                        or not np.allclose(truth,d['truth'][sl,0],rtol=0,atol=1e-8)):
                    raise ValueError('truth or matched-preparation invariance mismatch')
                noiseless = noiseless_check(rho,truth,e,rates,maps)
                for name in METHODS + ('epsilon',):
                    saved = d[f'noiseless_error_{name}'][sl,ei]
                    if not np.allclose(saved,noiseless[name],rtol=0,atol=1e-8,equal_nan=True):
                        raise ValueError('noiseless recovery record mismatch')
                for budget in BUDGETS:
                    counts = {}
                    for name in DESIGNS:
                        table = d[f'counts_b{budget}_{name}']
                        cells = len(maps[name].cells)
                        if (table.shape != (9*n,3,cells,4) or not np.issubdtype(table.dtype,np.integer)
                                or np.any(table[sl,ei]<0) or not np.all(table[sl,ei].sum(axis=-1)==budget//cells)):
                            raise ValueError(f'shot counts invalid: {name}/{budget}')
                        counts[name] = table[sl,ei]
                    values,flags,estimate = predictions(counts,rates,e,median,maps)
                    for name in METHODS:
                        prediction = d[f'prediction_b{budget}_{name}']
                        fallback = d[f'fallback_b{budget}_{name}']
                        if prediction.shape != (9*n,3) or fallback.shape != (9*n,3) or fallback.dtype != bool:
                            raise ValueError('prediction shape or flag invalid')
                        max_forecast_error = max(max_forecast_error,float(np.max(np.abs(prediction[sl,ei]-values[name]))))
                        if (not np.allclose(prediction[sl,ei],values[name],rtol=1e-9,atol=1e-8)
                                or not np.array_equal(fallback[sl,ei],flags[name])):
                            raise ValueError(f'prediction or fallback mismatch: {name}/{budget}')
                    for key,value in [('epsilon_raw',estimate.e_raw),('epsilon_hat',estimate.e_hat)]:
                        stored = d[f'{key}_b{budget}']
                        if stored.shape != (9*n,3) or not np.allclose(stored[sl,ei],value,rtol=0,atol=1e-12):
                            raise ValueError(f'{key} mismatch')
        rows[seed] = d
    summary = summarize(rows)
    if not _near_equal(summary,json.loads((path/'summary.json').read_text())):
        raise ValueError('summary mismatch')
    return {'status':'verified','phase':phase,'cases':len(rows)*9*n,
            'max_truth_error':max_truth_error,'max_prediction_error':max_forecast_error,'summary':summary}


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
