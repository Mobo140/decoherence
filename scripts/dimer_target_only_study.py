"""Prespecified K comparison of reference and target-only dimer measurements.

Use --phase pilot or final and a new output directory. Each row is one paired
physical case. Repeated assignments share nested samples; remaining streams
are independent. No cases are selected by their outcome or prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from scripts.dimer_joint_budget import make_cases, paired_draws, sample_cells
from src.evaluation.dimer_generator import infer_generator, reference_probabilities
from src.evaluation.dimer_recalibrated import lifetimes, predict as known_predict
from src.evaluation.dimer_target_only import probabilities, predict as target_predict
from src.physics.kondo_bath import bath_rate

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {'pilot': (153401,), 'final': (153411, 153412, 153413)}
N_PER_BIN = {'pilot': 4, 'final': 48}
METHODS = ('R20', 'T20', 'T9', 'R160', 'Known')
CONTRASTS = (('T20_minus_R20', 1, 0), ('T9_minus_R20', 2, 0),
             ('T9_minus_T20', 2, 1), ('R20_minus_R160', 0, 3))
SOURCES = ('scripts/dimer_target_only_study.py', 'scripts/dimer_joint_budget.py',
           'src/evaluation/dimer_target_only.py', 'src/evaluation/dimer_generator.py',
           'src/evaluation/dimer_recalibrated.py', 'src/evaluation/dimer_measurements.py',
           'src/physics/dimer_modes.py')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample(p, shots, seed, cases, tag):
    return sample_cells(p, shots, seed, cases['strata'], cases['state_index'], 40, tag)


def draw_counts(cases, seed):
    rho, j, k = cases['states'], cases['J'], cases['k']
    two = probabilities('two_time', rho, j, k)
    short = probabilities('short', rho, j, k)
    require(np.allclose(two[:, [0, 2]], short[:, :2], rtol=0, atol=1e-12), 'shared laws mismatch')
    r20 = sample(two[:, :7], 3600, seed, cases, 1)
    t20_0 = r20 + sample(two[:, :7], 527, seed, cases, 2)
    r160 = t20_0 + sample(two[:, :7], 1273, seed, cases, 3)
    shared7000 = r160 + sample(two[:, :7], 1600, seed, cases, 4)
    known = shared7000 + sample(two[:, :7], 2000, seed, cases, 5)
    short_common = shared7000[:, [0, 2]]
    short_extra = sample(short[:, 2:], 7000, seed, cases, 6)
    t9 = np.concatenate((short_common, short_extra), axis=1)
    t20 = np.concatenate((t20_0, sample(two[:, 7:], 4873, seed, cases, 7)), axis=1)
    p20 = reference_probabilities(j, k, 20.)
    p160 = reference_probabilities(j, k, 160.)
    short_ref = sample(p20[:, :1], 2520, seed, cases, 8)
    short_ref20 = short_ref + sample(p20[:, :1], 1260, seed, cases, 9)
    refs20 = np.concatenate((short_ref20, sample(p20[:, 1:], 34020, seed, cases, 10)), axis=1)
    refs160 = np.concatenate((short_ref, sample(p160[:, 1:], 22680, seed, cases, 11)), axis=1)
    return {'counts_R20': r20, 'counts_T20': t20, 'counts_T9': t9,
            'counts_R160': r160, 'counts_Known': known,
            'references_R20': refs20, 'references_R160': refs160}


def predictions(cases, counts):
    n = len(cases['J'])
    times = np.empty((n, 5)); jhat = np.empty((n, 5)); khat = np.empty((n, 5))
    fallback = np.empty((n, 5), dtype=bool)
    loss = np.full((n, 5), np.nan)
    converged = np.ones((n, 5), dtype=bool)
    for i, method in enumerate(METHODS):
        if method in ('T20', 'T9'):
            fit = target_predict('two_time' if method == 'T20' else 'short', counts[f'counts_{method}'])
            jhat[:, i], khat[:, i], loss[:, i] = fit.J, fit.k, fit.loss
            converged[:, i] = fit.converged
            require(np.all(np.isfinite(fit.loss)), f'{method}: nonfinite residual')
        else:
            if method == 'Known':
                jhat[:, i], khat[:, i] = cases['J'], cases['k']
            else:
                fitted = infer_generator(counts[f'references_{method}'], 20 if method == 'R20' else 160)
                jhat[:, i], khat[:, i] = fitted.J, fitted.k
            fit = known_predict('seven', counts[f'counts_{method}'], jhat[:, i], khat[:, i])
        times[:, i], fallback[:, i] = fit.time, fit.fallback
    require(np.all(np.isfinite(times)) and np.all(np.isfinite(jhat)) and np.all(np.isfinite(khat))
            and np.all((jhat >= .4) & (jhat <= 1.2)) and np.all((khat >= 0) & (khat <= 1)),
            'nonfinite or invalid forecast; no case is excluded')
    return {'predictions': times, 'J_hat': jhat, 'k_hat': khat, 'fallback': fallback,
            'loss': loss, 'converged': converged}


def generate_seed(seed, n):
    cases = make_cases(seed, n)
    cases['truth'] = lifetimes(cases['states'], cases['J'], cases['k'])
    require(np.all(np.isfinite(cases['truth'])) and np.all(cases['truth'] > 0), 'undefined truth')
    counts = draw_counts(cases, seed)
    return {**cases, **counts, **predictions(cases, counts)}


def validate(data, n):
    size = 9*n
    require(data['predictions'].shape == data['J_hat'].shape == data['k_hat'].shape
            == data['fallback'].shape == data['loss'].shape == data['converged'].shape == (size, 5),
            'invalid prediction arrays')
    state = data['states']
    require(state.shape == (size, 4, 4) and data['truth'].shape == (size,)
            and np.all(np.isfinite(state)) and np.allclose(state, state.swapaxes(-1,-2).conj(), atol=1e-10, rtol=0)
            and np.allclose(np.trace(state, axis1=-2, axis2=-1), 1, atol=1e-10, rtol=0)
            and np.all(np.linalg.eigvalsh(state) >= -1e-10)
            and np.all(np.isfinite(data['truth'])) and np.all(data['truth'] > 0), 'invalid states or truth')
    require(data['fallback'].dtype == data['converged'].dtype == np.bool_
            and np.all(np.isfinite(data['predictions'])) and np.all(np.isfinite(data['J_hat']))
            and np.all(np.isfinite(data['k_hat'])) and np.all(np.isfinite(data['loss'][:, [1, 2]]))
            and np.all(np.isnan(data['loss'][:, [0, 3, 4]])) and np.all(data['predictions'] > 0)
            and np.all((data['J_hat'] >= .4) & (data['J_hat'] <= 1.2))
            and np.all((data['k_hat'] >= 0) & (data['k_hat'] <= 1))
,
            'invalid forecasts')
    expected_strata = np.repeat(np.array([(j, k) for j in range(3) for k in range(3)]), n, axis=0)
    require(np.array_equal(data['strata'], expected_strata)
            and np.array_equal(data['state_index'], np.tile(np.arange(n), 9)), 'invalid IDs')
    j, k = data['J'], data['k']
    require(j.shape == k.shape == (size,) and np.all(np.isfinite(j)) and np.all(np.isfinite(k))
            and np.all((j >= .4+.8*expected_strata[:, 0]/3) & (j < .4+.8*(expected_strata[:, 0]+1)/3))
            and np.all((k >= expected_strata[:, 1]/3) & (k < (expected_strata[:, 1]+1)/3))
            and np.array_equal(data['J_hat'][:, 4], j) and np.array_equal(data['k_hat'][:, 4], k),
            'invalid case parameters')
    for name, shots in (('R20', [3600]*7), ('T20', [4127]*7+[4873]*7),
                        ('T9', [7000]*9), ('R160', [5400]*7), ('Known', [9000]*7),
                        ('references_R20', [3780, 34020]), ('references_R160', [2520, 22680])):
        key = name if name.startswith('references') else f'counts_{name}'
        a = data[key]
        require(a.shape == (size, len(shots), 4) and np.issubdtype(a.dtype, np.integer)
                and np.all(a >= 0) and np.all(a.sum(axis=-1) == shots), f'invalid {key}')
    r20, t20, t9, r160, known = (data[f'counts_{m}'] for m in METHODS)
    require(np.all(r20 <= t20[:, :7]) and np.all(t20[:, :7] <= r160)
            and np.all(r160 <= known) and np.all(r160[:, [0, 2]] <= t9[:, :2])
            and np.all(t9[:, :2] <= known[:, [0, 2]])
            and np.all(data['references_R160'][:, 0] <= data['references_R20'][:, 0]),
            'shared counts are not nested')


def summarize(rows, draws=10000):
    groups, per_seed = [], {}
    for seed, data in rows:
        truth, pred, strata = data['truth'], data['predictions'], data['strata']
        err = pred-truth[:, None]
        losses = abs(err)
        per_seed[str(seed)] = {name: {'mae': float(losses[:, i].mean()), 'bias': float(err[:, i].mean()),
                                     'p90': float(np.quantile(losses[:, i], .9)),
                                     'fallbacks': int(data['fallback'][:, i].sum()),
                                     'J_boundary': int(np.sum((data['J_hat'][:, i] <= .4+1e-8)
                                                              | (data['J_hat'][:, i] >= 1.2-1e-8))),
                                     'k_boundary': int(np.sum((data['k_hat'][:, i] <= 1e-8)
                                                              | (data['k_hat'][:, i] >= 1-1e-8))),
                                     'nonconverged': int((~data['converged'][:, i]).sum())}
                               for i, name in enumerate(METHODS)}
        for j in range(3):
            for k in range(3):
                group = losses[(strata[:, 0] == j) & (strata[:, 1] == k)]
                require(len(group) > 0, 'empty bootstrap stratum')
                groups.append(group)
    sampled = paired_draws(groups, np.random.default_rng(153419), draws)
    contrast = {}
    for name, a, b in CONTRASTS:
        diff = sampled[:, a]-sampled[:, b]
        contrast[name] = {'estimate': float(np.mean([np.mean(x[:, a]-x[:, b]) for x in groups])),
                          'interval_95': np.quantile(diff, [.025, .975]).tolist(),
                          'interval_bonferroni_98_75': np.quantile(diff, [.00625, .99375]).tolist(),
                          'per_seed': {str(seed): float(per_seed[str(seed)][METHODS[a]]['mae']-
                                                        per_seed[str(seed)][METHODS[b]]['mae'])
                                       for seed, _ in rows}}
    all_err = np.concatenate([data['predictions']-data['truth'][:, None] for _, data in rows])
    aggregate = {}
    for i, name in enumerate(METHODS):
        aggregate[name] = {'mae': float(np.mean(abs(all_err[:, i]))),
                           'bias': float(np.mean(all_err[:, i])),
                           'p90': float(np.quantile(abs(all_err[:, i]), .9))}
        for metric in ('fallbacks', 'J_boundary', 'k_boundary', 'nonconverged'):
            aggregate[name][metric] = sum(per_seed[str(seed)][name][metric] for seed, _ in rows)
    return {'methods': aggregate, 'per_seed': per_seed, 'contrasts': contrast,
            'primary': 'T20_minus_R20', 'bootstrap': {'draws': draws, 'seed': 153419,
            'stratification': 'seed and J/k bin', 'simultaneous_family_size': 4},
            'aggregation': 'pooled cases; equal seed weights because cohort sizes are equal',
            'scope': 'prespecified pilot or final; no cases excluded'}


def run(phase, out):
    require(phase in SEEDS, 'invalid phase')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows, hashes = [], {}
    for seed in SEEDS[phase]:
        data = generate_seed(seed, N_PER_BIN[phase])
        validate(data, N_PER_BIN[phase])
        name = f'seed_{seed}.npz'
        np.savez_compressed(out/name, **data)
        hashes[name] = sha(out/name)
        rows.append((seed, data))
    summary = summarize(rows)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    manifest = {'phase': phase, 'seeds': list(SEEDS[phase]), 'n_per_stratum_seed': N_PER_BIN[phase],
                'budget': 63000, 'methods': list(METHODS), 'outcome_order': ['++', '+-', '-+', '--'],
                'design': {'R20': [3600, 3780, 34020], 'T20': [4127, 4873], 'T9': [7000],
                           'R160': [5400, 2520, 22680], 'Known': [9000]},
                'shots_time': {'R20': 682290, 'T20': 682220, 'T9': 42000, 'R160': 3630060, 'Known': 0},
                'delay_max': {'R20': 20, 'T20': 20, 'T9': 1.5, 'R160': 160, 'Known': 0},
                'truth': 'continuous relative l1 threshold', 'g': .1, 'theta': .2,
                'loss_nan': 'not applicable to R20, R160, Known',
                'boundary_tolerance': 1e-8, 'raw_sha256': hashes,
                'summary_sha256': sha(out/'summary.json'), 'source_sha256': {s: sha(ROOT/s) for s in SOURCES},
                'bath_rate_source_sha256': hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest(),
                'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__}}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')


def verify(out):
    out = Path(out)
    manifest = json.loads((out/'manifest.json').read_text())
    phase = manifest.get('phase')
    require(phase in SEEDS and manifest['seeds'] == list(SEEDS[phase])
            and manifest['n_per_stratum_seed'] == N_PER_BIN[phase]
            and manifest['budget'] == 63000 and manifest['methods'] == list(METHODS)
            and manifest['g'] == .1 and manifest['theta'] == .2 and manifest['boundary_tolerance'] == 1e-8
            and manifest['delay_max'] == {'R20': 20, 'T20': 20, 'T9': 1.5, 'R160': 160, 'Known': 0}
            and manifest['outcome_order'] == ['++', '+-', '-+', '--']
            and manifest['shots_time'] == {'R20': 682290, 'T20': 682220, 'T9': 42000, 'R160': 3630060, 'Known': 0}
            and manifest['design'] == {'R20': [3600, 3780, 34020], 'T20': [4127, 4873],
                                       'T9': [7000], 'R160': [5400, 2520, 22680], 'Known': [9000]},
            'invalid manifest specification')
    require(set(manifest['source_sha256']) == set(SOURCES), 'invalid source identifiers')
    for path in SOURCES:
        require(sha(ROOT/path) == manifest['source_sha256'][path], f'source changed: {path}')
    require(hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()
            == manifest['bath_rate_source_sha256'], 'bath_rate changed')
    require(set(manifest['raw_sha256']) == {f'seed_{seed}.npz' for seed in SEEDS[phase]},
            'invalid archive identifiers')
    require(sha(out/'summary.json') == manifest['summary_sha256'], 'summary hash mismatch')
    rows = []
    for seed in SEEDS[phase]:
        name = f'seed_{seed}.npz'
        require(sha(out/name) == manifest['raw_sha256'][name], 'archive hash mismatch')
        with np.load(out/name, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        validate(data, N_PER_BIN[phase])
        rows.append((seed, data))
    summary = summarize(rows)
    require(summary == json.loads((out/'summary.json').read_text()), 'summary mismatch')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=tuple(SEEDS))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--summarize', type=Path)
    args = parser.parse_args()
    if args.summarize:
        if args.phase or args.out:
            parser.error('--summarize cannot be combined with --phase or --out')
        print(json.dumps(verify(args.summarize), indent=2, allow_nan=False))
    else:
        if not args.phase or not args.out:
            parser.error('--phase and --out are required')
        run(args.phase, args.out)


if __name__ == '__main__':
    main()
