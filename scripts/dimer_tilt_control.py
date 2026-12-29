"""Descriptive paired WV/UV comparison on the existing continuous series I.

This reuses the already observed cases and calibration counts. It is not a
new independent test. Only the WV target cell is newly sampled; the other four
cells are shared with the archived UV measurement. No states are written.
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

from src.evaluation.dimer_generator import infer_generator
from src.evaluation.dimer_tilted import predict, probabilities
from src.physics.dimer_modes import ENERGY_BASIS, dimer_rates
from src.physics.kondo_bath import bath_rate

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (153111, 153112, 153113)
DRAW_SEEDS = (153131, 153132, 153133)
SOURCE_ID = 'joint_final'
SCOPE = 'descriptive reuse of series I; not a new independent test'
CODE_PATHS = ('scripts/dimer_tilt_control.py', 'src/evaluation/dimer_tilted.py',
              'src/evaluation/dimer_generator.py', 'src/evaluation/dimer_recalibrated.py',
              'src/physics/dimer_modes.py')
METHODS = ('uv_known', 'wv_known', 'uv_estimated', 'wv_estimated',
           'uv_noiseless_estimated', 'wv_noiseless_estimated')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bath_hash():
    return hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()


def source_manifest(source):
    source = Path(source).resolve()
    manifest = json.loads((source/'manifest.json').read_text())
    require(manifest.get('phase') == 'final' and manifest.get('seeds') == list(SEEDS)
            and manifest.get('n_per_stratum_seed') == 96, 'unexpected source study')
    plan = manifest.get('plan', {}).get('overall')
    require(plan == {'fraction': .4, 'ratio': .1, 'delay': 160}, 'unexpected calibration plan')
    require(manifest.get('budgets') == [6300, 63000] and manifest.get('g') == .1
            and manifest.get('theta') == .2 and manifest.get('reference_first_delay') == .5
            and manifest.get('clock_intensity') == 1 and manifest.get('cases') == 'continuous stratified'
            and manifest.get('counts_outcome_order') == ['++', '+-', '-+', '--'],
            'unexpected source specifications')
    allocation = manifest['allocation_and_shots_time']['63000']['overall']['five']
    require(allocation['target_per_cell'] == 7560 and allocation['reference_01'] == 2520
            and allocation['reference_00'] == 22680 and allocation['total'] == 63000,
            'unexpected source allocation')
    hashes = manifest['raw_sha256']
    require(set(hashes) == {f'seed_{seed}.npz' for seed in SEEDS}, 'unexpected source files')
    for seed in SEEDS:
        name = f'seed_{seed}.npz'
        require(name in hashes and sha(source/name) == hashes[name], f'source hash mismatch: {name}')
    require(sha(source/'summary.json') == manifest['summary_sha256'], 'source summary hash mismatch')
    return manifest


def validate_cases(data, n_per_bin):
    n = 9*n_per_bin
    expected_strata = np.repeat(np.array([(j, k) for j in range(3) for k in range(3)]),
                                n_per_bin, axis=0)
    require(np.array_equal(data['strata'], expected_strata), 'unexpected strata')
    require(np.array_equal(data['state_index'], np.tile(np.arange(n_per_bin), 9)), 'unexpected IDs')
    j, k = data['J'], data['k']
    require(j.shape == k.shape == data['truth'].shape == (n,), 'case dimensions')
    require(np.all(np.isfinite(j)) and np.all(np.isfinite(k))
            and np.all(np.isfinite(data['truth'])) and np.all(data['truth'] > 0), 'invalid case')
    require(np.all((j >= .4+.8*expected_strata[:, 0]/3)
                   & (j < .4+.8*(expected_strata[:, 0]+1)/3))
            and np.all((k >= expected_strata[:, 1]/3)
                       & (k < (expected_strata[:, 1]+1)/3)), 'parameters outside bins')
    target = data['b63000_target_reduced5']
    refs = data['b63000_overall_references']
    require(target.shape == (n, 5, 4) and refs.shape == (n, 2, 4)
            and np.issubdtype(target.dtype, np.integer) and np.issubdtype(refs.dtype, np.integer)
            and np.all(target >= 0) and np.all(refs >= 0)
            and np.all(target.sum(axis=-1) == 7560)
            and np.all(refs.sum(axis=-1) == [2520, 22680]), 'invalid archived counts')
    require(data['states'].shape == (n, 4, 4), 'state dimensions')


def sample_wv(p, strata, indices, seed):
    """Independent per-case keyed streams, with no outcome-based selection."""
    result = np.empty((len(p), 4), dtype=np.uint32)
    for i, ((j, k), case) in enumerate(zip(strata, indices)):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(int(j), int(k), int(case))))
        result[i] = rng.multinomial(7560, p[i])
    return result


def process(data, draw_seed, n_per_bin=96):
    validate_cases(data, n_per_bin)
    state, j, k = data['states'], data['J'], data['k']
    est = infer_generator(data['b63000_overall_references'], 160.)
    if 'b63000_overall_J_hat' in data:
        require(np.allclose(est.J, data['b63000_overall_J_hat'], rtol=0, atol=1e-10)
                and np.allclose(est.k, data['b63000_overall_k_hat'], rtol=0, atol=1e-10),
                'recomputed calibration differs from source')
    uv_counts = data['b63000_target_reduced5']
    p_wv = probabilities(state, j, k, True)
    wv_new = sample_wv(p_wv[:, 3], data['strata'], data['state_index'], draw_seed)
    wv_counts = uv_counts.copy()
    wv_counts[:, 3] = wv_new
    p_uv = probabilities(state, j, k, False)
    inputs = ((uv_counts, j, k, False), (wv_counts, j, k, True),
              (uv_counts, est.J, est.k, False), (wv_counts, est.J, est.k, True),
              (p_uv, est.J, est.k, False), (p_wv, est.J, est.k, True))
    results = [predict(counts, jj, kk, tilted=tilted) for counts, jj, kk, tilted in inputs]
    return {'wv_counts': wv_new, 'state_index': data['state_index'].copy(),
            'strata': data['strata'].copy(),
            'predictions': np.stack([r.time for r in results], axis=1),
            'fallback': np.stack([r.fallback for r in results], axis=1)}


def paired_summary(rows, draws=5000):
    groups = []
    all_pred, all_truth, all_flags = [], [], []
    for data, result in rows:
        truth, pred, flags, strata = data['truth'], result['predictions'], result['fallback'], data['strata']
        require(pred.shape == flags.shape == (len(truth), len(METHODS))
                and np.all(np.isfinite(pred)) and flags.dtype == np.bool_, 'invalid predictions')
        all_pred.append(pred)
        all_truth.append(truth)
        all_flags.append(flags)
        loss = np.abs(pred-truth[:, None])
        for j in range(3):
            for k in range(3):
                group = loss[(strata[:, 0] == j) & (strata[:, 1] == k)]
                require(len(group) > 0, 'empty stratum')
                groups.append(np.stack((group[:, 1]-group[:, 0], group[:, 3]-group[:, 2]), axis=1))
    p, t, f = np.concatenate(all_pred), np.concatenate(all_truth), np.concatenate(all_flags)
    metrics = {name: {'mae': float(np.mean(abs(p[:, i]-t))),
                      'bias': float(np.mean(p[:, i]-t)), 'fallbacks': int(f[:, i].sum()),
                      'finite_shot_target': i < 4,
                      'target_data': ('sampled counts' if i < 4 else
                                      'exact probabilities; not finite-shot data')}
               for i, name in enumerate(METHODS)}
    rng = np.random.default_rng(153139)
    boot = np.empty((draws, 2))
    for start in range(0, draws, 128):
        size = min(128, draws-start)
        total = np.zeros((size, 2))
        for group in groups:
            index = rng.integers(len(group), size=(size, len(group)))
            total += group[index].mean(axis=1)
        boot[start:start+size] = total/len(groups)
    contrasts = {}
    for column, label in enumerate(('known', 'estimated')):
        point = float(np.mean([x[:, column].mean() for x in groups]))
        contrasts[label] = {'wv_minus_uv_mae': point,
                            'bootstrap_95_percentile': np.quantile(boot[:, column], [.025, .975]).tolist()}
    return {'cases': len(t), 'methods': metrics, 'paired_wv_minus_uv': contrasts,
            'bootstrap': {'seed': 153139, 'draws': draws, 'strata': 'seed and J/k bin',
                          'interpretation': 'descriptive, not a new independent test'},
            'noiseless_diagnostic': 'exact target probabilities; same estimated generators; outside shot budgets'}


def witness():
    j, k0, k1, mu, nu = np.pi/4, .5, .52, .25, .1
    r0, r1 = dimer_rates(j, .1, .2, k0), dimer_rates(j, .1, .2, k1)
    b = mu*(np.exp(-r1.rank1*.5)-np.exp(-r0.rank1*.5))/np.exp(-r1.singlet_triplet*.5)
    states = []
    for x in (0., b):
        e = np.diag([1/8, 1/2, 1/8, 1/4]).astype(complex)
        e[0, 2], e[2, 0] = -1j*x/2, 1j*x/2
        e[1, 3], e[3, 1] = 1j*(nu-x)/2, -1j*(nu-x)/2
        states.append(ENERGY_BASIS @ e @ ENERGY_BASIS.conj().T)
    states = np.array(states)
    times = {}
    for tilted, name in ((False, 'UV'), (True, 'WV')):
        p = probabilities(states, j, [k0, k1], tilted)
        times[name] = predict(p, j, k0, tilted).time.tolist()
    require(abs(times['UV'][0]-times['UV'][1]) < 1e-9, 'UV witness changed')
    require(abs(times['WV'][0]-times['WV'][1]) > 1e-9, 'WV witness not separated')
    return {'J': j, 'k_true': [k0, k1], 'shared_estimated_k': k0, 'nu': nu,
            'predictions': times, 'scope': 'exact probabilities; fixed illustrative pair'}


def read_data(source, seed):
    with np.load(Path(source)/f'seed_{seed}.npz', allow_pickle=False) as archive:
        return {key: archive[key] for key in ('J', 'k', 'states', 'truth', 'strata', 'state_index',
                                               'b63000_target_reduced5', 'b63000_overall_references',
                                               'b63000_overall_J_hat', 'b63000_overall_k_hat')}


def run(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    require(not out.is_relative_to(source), 'output cannot be inside source archive')
    source_manifest(source)
    require(not out.exists(), 'output already exists')
    rows = [(read_data(source, seed), seed, draw) for seed, draw in zip(SEEDS, DRAW_SEEDS)]
    for data, _, _ in rows:
        validate_cases(data, 96)
    out.mkdir(parents=True, exist_ok=False)
    saved, summaries = {}, []
    for data, seed, draw in rows:
        result = process(data, draw)
        name = f'seed_{seed}.npz'
        np.savez_compressed(out/name, **result)
        saved[name] = sha(out/name)
        summaries.append((data, result))
    summary = paired_summary(summaries)
    summary['counterexample'] = witness()
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    manifest = {'source_id': SOURCE_ID, 'phase': 'final_descriptive', 'source_manifest_sha256': sha(source/'manifest.json'),
                'source_raw_sha256': source_manifest(source)['raw_sha256'],
                'seeds': list(SEEDS), 'wv_draw_seeds': list(DRAW_SEEDS), 'methods': list(METHODS),
                'budget': 63000, 'target_counts_per_cell': 7560, 'target_total': 37800,
                'reference_counts': [2520, 22680], 'reference_first_delay': .5,
                'reference_delay': 160, 'target_delay': .5,
                'wv_target_index': 3, 'shared_target_indices': [0, 1, 2, 4], 'raw_sha256': saved, 'summary_sha256': sha(out/'summary.json'),
                'code_sha256': {path: sha(ROOT/path) for path in CODE_PATHS},
                'bath_rate_sha256': bath_hash(),
                'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
                'scope': SCOPE}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')


def verify(out, source=None):
    out = Path(out).resolve()
    manifest = json.loads((out/'manifest.json').read_text())
    source = Path(source or ROOT/'experiments/results/dimer_readout_20261215/joint_final').resolve()
    require(sha(source/'manifest.json') == manifest['source_manifest_sha256'], 'source manifest changed')
    original = source_manifest(source)
    require(original['raw_sha256'] == manifest['source_raw_sha256'], 'source hashes changed')
    require(manifest.get('source_id') == SOURCE_ID and manifest.get('phase') == 'final_descriptive'
            and manifest.get('scope') == SCOPE and manifest.get('seeds') == list(SEEDS)
            and manifest.get('wv_draw_seeds') == list(DRAW_SEEDS)
            and manifest.get('methods') == list(METHODS) and manifest.get('budget') == 63000
            and manifest.get('target_counts_per_cell') == 7560 and manifest.get('target_total') == 37800
            and manifest.get('reference_counts') == [2520, 22680] and manifest.get('reference_first_delay') == .5
            and manifest.get('reference_delay') == 160 and manifest.get('target_delay') == .5
            and manifest.get('wv_target_index') == 3 and manifest.get('shared_target_indices') == [0, 1, 2, 4],
            'invalid manifest specifications')
    require(set(manifest['raw_sha256']) == {f'seed_{seed}.npz' for seed in SEEDS},
            'invalid output archive names')
    require(set(manifest['code_sha256']) == set(CODE_PATHS), 'invalid code hash identifiers')
    require(manifest.get('bath_rate_sha256') == bath_hash(), 'bath_rate changed')
    require(sha(out/'summary.json') == manifest['summary_sha256'], 'summary hash mismatch')
    for file in CODE_PATHS:
        require(sha(ROOT/file) == manifest['code_sha256'][file], f'code changed: {file}')
    rows = []
    for seed, draw in zip(SEEDS, DRAW_SEEDS):
        name = f'seed_{seed}.npz'
        require(sha(out/name) == manifest['raw_sha256'][name], f'output hash mismatch: {name}')
        data = read_data(source, seed)
        expected = process(data, draw)
        with np.load(out/name, allow_pickle=False) as saved:
            require(set(saved.files) == set(expected), 'unexpected output fields')
            for key, value in expected.items():
                require(np.array_equal(saved[key], value), f'recomputed {name}/{key} mismatch')
            rows.append((data, {key: saved[key] for key in saved.files}))
    expected_summary = paired_summary(rows)
    expected_summary['counterexample'] = witness()
    require(json.loads((out/'summary.json').read_text()) == expected_summary, 'summary does not recompute')
    return expected_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=None)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    if bool(args.out) == bool(args.verify):
        parser.error('specify exactly one of --out or --verify')
    if args.verify:
        verify(args.verify, args.source)
    else:
        source = args.source or ROOT/'experiments/results/dimer_readout_20261215/joint_final'
        run(source, args.out)


if __name__ == '__main__':
    main()
