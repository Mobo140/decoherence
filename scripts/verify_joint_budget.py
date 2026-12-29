#!/usr/bin/env python3
"""Audit the joint-budget archives without regenerating or fitting any data.

Every stored forecast is replayed from its own target/reference counts.  A
small sample is additionally checked using the original measurement map and
scalar physical formulas. Source hashes are reported separately from failures
of the archived evidence. Manifests provide integrity checks, not signatures.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from src.evaluation.dimer_generator import infer_generator, infer_single
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.evaluation.dimer_recalibrated import lifetimes, predict, probabilities
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time
from src.physics.kondo_bath import bath_rate

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = (.2, .4, .6, .8)
RATIOS = (.1, .25, .5)
DELAYS = (20, 80, 160)
BUDGETS = (6300, 63000)
SEEDS = {'final': (153111, 153112, 153113), 'grid': (153121, 153122, 153123)}
DESIGNS = {'5': 'five', '7': 'seven', '9': 'nine'}
SOURCES = ('scripts/dimer_joint_budget.py', 'src/evaluation/dimer_generator.py',
           'src/evaluation/dimer_recalibrated.py', 'src/evaluation/dimer_measurements.py',
           'src/physics/dimer_modes.py')
METHODS = ('paid5', 'paid7', 'paid9', 'known_reduced5', 'known_reduced7',
           'known_reduced9', 'full5', 'full7', 'full9', 'early7', 'single7', 'single5')
CONTRASTS = (('paid7_minus_full7', 'paid7', 'full7'),
             ('known_reduced7_minus_full7', 'known_reduced7', 'full7'),
             ('paid7_minus_known_reduced7', 'paid7', 'known_reduced7'),
             ('paid5_minus_paid9', 'paid5', 'paid9'),
             ('paid7_minus_paid9', 'paid7', 'paid9'),
             ('early7_minus_paid7', 'early7', 'paid7'),
             ('single7_minus_paid7', 'single7', 'paid7'),
             ('paid5_minus_full5', 'paid5', 'full5'),
             ('paid9_minus_full9', 'paid9', 'full9'))


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def file_in(root, name):
    require(Path(name).name == name and name not in ('.', '..'), 'unsafe archive name')
    path = root / name
    require(path.is_file() and not path.is_symlink(), f'missing or unsafe file: {name}')
    return path


def read_json(root, name):
    return json.loads(file_in(root, name).read_text())


def archive(root, name, digest):
    path = file_in(root, name)
    require(sha(path) == digest, f'archive hash mismatch: {name}')
    with np.load(path, allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), f'duplicate fields: {name}')
        return {key: data[key] for key in data.files}


def close(a, b, label, atol=1e-8, rtol=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape, f'{label}: shape mismatch {a.shape} vs {b.shape}')
    require(np.all(np.isfinite(a)) and np.all(np.isfinite(b)), f'{label}: nonfinite')
    require(np.allclose(a, b, atol=atol, rtol=rtol), f'{label}: value mismatch')


def equal(a, b, label):
    require(np.array_equal(a, b), f'{label}: mismatch')


def source_status(expected, bath_digest):
    require(set(expected) == set(SOURCES), 'source hash list differs from expected')
    changed, missing = [], []
    for name in SOURCES:
        path = ROOT/name
        if not path.is_file():
            missing.append(name)
        elif sha(path) != expected[name]:
            changed.append(name)
    current = hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()
    return {'changed': changed, 'missing': missing,
            'bath_rate_changed': current != bath_digest}


def check_cases(data, n, grid=False, seed=None):
    count = 9*n
    J, k, states = data['J'], data['k'], data['states']
    strata, index = data['strata'], data['state_index']
    require(J.shape == k.shape == (count,) and states.shape == (count, 4, 4), 'case shapes')
    expected_strata = np.repeat(np.array([(j, q) for j in range(3) for q in range(3)]), n, axis=0)
    equal(strata, expected_strata, 'strata')
    equal(index, np.tile(np.arange(n), 9), 'state index')
    require(np.all(np.isfinite(J)) and np.all(np.isfinite(k)), 'nonfinite parameters')
    if grid:
        equal(J, np.array([.4, .8, 1.2])[strata[:, 0]], 'grid J')
        equal(k, np.array([0., .5, 1.])[strata[:, 1]], 'grid k')
    else:
        require(np.all((J >= .4+.8*strata[:, 0]/3) & (J < .4+.8*(strata[:, 0]+1)/3)), 'J strata')
        require(np.all((k >= strata[:, 1]/3) & (k < (strata[:, 1]+1)/3)), 'k strata')
    if seed is not None:
        for row, ((ji, ki), idx) in enumerate(zip(strata, index)):
            keys = (int(ji), int(ki), int(idx))
            if not grid:
                random = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, *keys)))
                j_draw = .4+.8*(ji+random.random())/3
                k_draw = (ki+random.random())/3
                close(J[row], j_draw, 'seeded J', atol=1e-15, rtol=0)
                close(k[row], k_draw, 'seeded k', atol=1e-15, rtol=0)
            random = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2, *keys)))
            z = random.standard_normal((4, 4))+1j*random.standard_normal((4, 4))
            rho = z @ z.conj().T
            rho /= np.trace(rho)
            close(states[row], rho, 'seeded state', atol=1e-15, rtol=0)
    require(np.all(np.isfinite(states)), 'nonfinite states')
    close(states, states.swapaxes(-1, -2).conj(), 'state Hermiticity', atol=1e-12)
    close(np.trace(states, axis1=-2, axis2=-1), np.ones(count), 'state traces', atol=1e-12)
    require(np.all(np.linalg.eigvalsh(states) >= -1e-10), 'non-PSD state')
    identities = [hashlib.sha256(np.ascontiguousarray(s).tobytes()).digest() for s in states]
    require(len(set(identities)) == count, 'duplicate states')
    close(data['truth'], lifetimes(states, J, k), 'truth')
    require(np.all(data['truth'] > 0), 'nonpositive truth')
    for i in sorted(set((0, count//2, count-1))):
        rates = dimer_rates(float(J[i]), .1, .2, float(k[i]))
        energy = ENERGY_BASIS.conj().T @ states[i] @ ENERGY_BASIS
        close(data['truth'][i], threshold_time(coherence_coordinates(energy), rates), 'scalar truth')
        for name in DESIGNS.values():
            model = build_measurement_map(rates, protocol_cells(name))
            close(probabilities(name, states[i:i+1], J[i], k[i])[0],
                  model.probabilities(states[i]), 'scalar probabilities', atol=2e-12)
    return set(identities)


def counts(value, shape, shots, label):
    value = np.asarray(value)
    require(value.shape == shape and np.issubdtype(value.dtype, np.integer), f'{label}: count shape or dtype')
    require(np.all(value >= 0), f'{label}: negative count')
    equal(value.sum(axis=-1), np.broadcast_to(shots, shape[:-1]), f'{label}: shot totals')


def reference_check(data, prefix, refs, delay, one=False):
    est = infer_single(refs) if one else infer_generator(refs, delay)
    for field in ('J_hat', 'k_hat', 'J_boundary', 'k_boundary', 'moment_clipped'):
        actual = getattr(est, {'J_hat': 'J', 'k_hat': 'k'}.get(field, field))
        value = data[prefix+field]
        if field in ('J_hat', 'k_hat'):
            close(value, actual, prefix+field, atol=1e-12)
        else:
            require(np.asarray(value).dtype == np.bool_, prefix+field+' dtype')
            equal(value, actual, prefix+field)
    return est


def forecast_check(data, key, name, shots, J, k, slow=False):
    result = predict(name, shots, J, k)
    close(data[key], result.time, key)
    require(data[key+'_fallback'].dtype == np.bool_, key+' fallback dtype')
    equal(data[key+'_fallback'], result.fallback, key+' fallback')
    if slow:
        for i in sorted(set((0, len(J)//2, len(J)-1))):
            rates = dimer_rates(float(J[i]), .1, .2, float(k[i]))
            model = build_measurement_map(rates, protocol_cells(name))
            coords = model.estimate(shots[i], method='gls')
            fallback = np.max(np.abs(coords)) < 1e-12
            expected = ((1/rates.singlet_triplet+1/rates.rank2)/2 if fallback
                        else threshold_time(coords, rates))
            close(data[key][i], expected, key+' independent scalar')
            equal(data[key+'_fallback'][i], fallback, key+' independent fallback')


def allocation(budget, fraction, ratio, cells):
    total = round(budget*fraction)
    first = round(total*ratio)
    require(total == budget*fraction and first == total*ratio, 'nonintegral allocation')
    require((budget-total) % cells == 0 and 0 < first < total, 'invalid allocation')
    return (budget-total)//cells, first, total-first


def verify_pilot(root):
    summary = read_json(root, 'summary.json')
    design = summary['design']
    require(design['seed'] == 153101 and design['budget'] == 63000
            and design['n_per_bin'] == 32, 'pilot design')
    equal(design['fractions'], FRACTIONS, 'pilot fractions')
    equal(design['ratios'], RATIOS, 'pilot ratios')
    equal(design['delays'], DELAYS, 'pilot delays')
    require(design['g'] == .1 and design['theta'] == .2 and design['target_cells'] == 7
            and design['reference_first_delay'] == .5, 'pilot physical settings')
    equal(design['counts_order'], ['++', '+-', '-+', '--'], 'outcome order')
    data = archive(root, 'raw.npz', design['raw_sha256'])
    ids = check_cases(data, 32, seed=153101)
    n = len(data['J'])
    require(data['target_counts'].shape == (4, n, 7, 4), 'pilot target shape')
    require(data['reference_first'].shape == (4, 3, n, 4), 'pilot first shape')
    require(data['reference_second'].shape == (4, 3, 3, n, 4), 'pilot second shape')
    shape = (4, 3, 3, n)
    for key in ('J_hat', 'k_hat', 'forecast', 'fallback', 'moment_clipped', 'J_boundary', 'k_boundary'):
        require(data[key].shape == shape, f'pilot {key}: shape')
    records = []
    for ti, delay in enumerate(DELAYS):
        for fi, fraction in enumerate(FRACTIONS):
            target, _, _ = allocation(63000, fraction, .5, 7)
            shots = data['target_counts'][fi]
            counts(shots, (n, 7, 4), target, 'pilot target')
            for ri, ratio in enumerate(RATIOS):
                _, first, second = allocation(63000, fraction, ratio, 7)
                left, right = data['reference_first'][fi, ri], data['reference_second'][fi, ri, ti]
                counts(left, (n, 4), first, 'pilot first')
                counts(right, (n, 4), second, 'pilot second')
                refs = np.stack((left, right), axis=1)
                est = infer_generator(refs, delay)
                idx = fi, ri, ti
                for field in ('J_hat', 'k_hat', 'moment_clipped', 'J_boundary', 'k_boundary'):
                    actual = getattr(est, {'J_hat': 'J', 'k_hat': 'k'}.get(field, field))
                    if field in ('J_hat', 'k_hat'):
                        close(data[field][idx], actual, 'pilot '+field, atol=1e-12)
                    else:
                        require(data[field].dtype == np.bool_, 'pilot flag dtype')
                        equal(data[field][idx], actual, 'pilot '+field)
                result = predict('seven', shots, est.J, est.k)
                close(data['forecast'][idx], result.time, 'pilot forecast')
                require(data['fallback'].dtype == np.bool_, 'pilot fallback dtype')
                equal(data['fallback'][idx], result.fallback, 'pilot fallback')
                if idx in ((0, 0, 0), (3, 2, 2)):
                    tmp = {'p': data['forecast'][idx], 'p_fallback': data['fallback'][idx]}
                    forecast_check(tmp, 'p', 'seven', shots, est.J, est.k, slow=True)
                error = data['forecast'][idx] - data['truth']
                records.append({'delay': delay, 'fraction': fraction, 'ratio': ratio,
                    'mae': float(np.abs(error).mean()), 'bias': float(error.mean()),
                    'fallbacks': int(data['fallback'][idx].sum()),
                    'J_boundary': int(data['J_boundary'][idx].sum()),
                    'k_boundary': int(data['k_boundary'][idx].sum()),
                    'moment_clipped': int(data['moment_clipped'][idx].sum()),
                    'shots': {'target_per_cell': target, 'reference_01': first,
                              'reference_00': second, 'total': 7*target+first+second},
                    'shots_time': .5*first+delay*second})
    for expected, observed in zip(records, summary['candidates'], strict=True):
        compare_tree(expected, observed, 'pilot candidate')
    key = lambda row: (row['mae'], row['delay'], row['fraction'], row['ratio'])
    winner = min(records, key=key)
    early = min((r for r in records if r['delay'] <= 20), key=key)
    compare_tree(winner, summary['winner'], 'pilot winner')
    compare_tree(early, summary['early_winner'], 'pilot early winner')
    selected = {name: {key: rec[key] for key in ('fraction', 'ratio', 'delay')}
                for name, rec in (('overall', winner), ('early', early))}
    return selected, ids, source_status(design['source_sha256'], design['bath_rate_source_sha256'])


def compare_tree(expected, actual, label):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(expected) == set(actual), label+' keys')
        for key in expected:
            compare_tree(expected[key], actual[key], label+'/'+str(key))
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(expected) == len(actual), label+' length')
        for i, (x, y) in enumerate(zip(expected, actual)):
            compare_tree(x, y, label+'/'+str(i))
    elif isinstance(expected, (float, np.floating)):
        close(expected, actual, label)
    else:
        require(expected == actual, label+' value')


def check_final_data(data, plan, n, grid, seed=None):
    ids = check_cases(data, n, grid, seed=seed)
    count = 9*n
    for budget in BUDGETS:
        prefix = f'b{budget}_'
        estimates = {}
        for arm in ('overall', 'early'):
            spec = plan[arm]
            _, first, second = allocation(budget, spec['fraction'], spec['ratio'], 7)
            ref = data[prefix+arm+'_references']
            counts(ref, (count, 2, 4), [first, second], prefix+arm+' refs')
            estimates[arm] = reference_check(data, prefix+arm+'_', ref, spec['delay'])
        total_ref = round(budget*plan['overall']['fraction'])
        single = data[prefix+'single_references']
        counts(single, (count, 4), total_ref, prefix+'single refs')
        estimates['single'] = reference_check(data, prefix+'single_', single, .5, one=True)
        for number, name in DESIGNS.items():
            target, _, _ = allocation(budget, plan['overall']['fraction'], plan['overall']['ratio'], int(number))
            reduced = data[prefix+'target_reduced'+number]
            full = data[prefix+'target_full'+number]
            counts(reduced, (count, int(number), 4), target, prefix+'reduced'+number)
            counts(full, (count, int(number), 4), budget//int(number), prefix+'full'+number)
            require(np.all(full >= reduced), prefix+'counts not nested')
            for arm, shots, J, k in (
                ('paid', reduced, estimates['overall'].J, estimates['overall'].k),
                ('known_reduced', reduced, data['J'], data['k']),
                ('full', full, data['J'], data['k'])):
                forecast_check(data, prefix+arm+number, name, shots, J, k, slow=(arm == 'paid'))
            if number in ('5', '7'):
                forecast_check(data, prefix+'single'+number, name, reduced,
                               estimates['single'].J, estimates['single'].k)
        early_target, _, _ = allocation(budget, plan['early']['fraction'], plan['early']['ratio'], 7)
        reduced = data[prefix+'early_target_reduced7']
        counts(reduced, (count, 7, 4), early_target, prefix+'early target')
        forecast_check(data, prefix+'early7', 'seven', reduced,
                       estimates['early'].J, estimates['early'].k)
        if plan['early']['fraction'] == plan['overall']['fraction']:
            equal(reduced, data[prefix+'target_reduced7'], prefix+' paired target')
        if plan['early'] == plan['overall']:
            equal(data[prefix+'early_references'], data[prefix+'overall_references'],
                  prefix+' paired references')
    return ids


def expected_costs(plan):
    costs = {}
    for budget in BUDGETS:
        arms = costs[str(budget)] = {}
        for arm, spec in plan.items():
            designs = ('7',) if arm == 'early' else ('5', '7', '9')
            arms[arm] = {}
            for number in designs:
                name = DESIGNS[number]
                target, first, second = allocation(budget, spec['fraction'], spec['ratio'], int(number))
                target_time = target if name == 'five' else 0
                entry = {'target_per_cell': target, 'reference_01': first,
                         'reference_00': second, 'total': int(number)*target+first+second,
                         'shots_time': target_time+.5*first+spec['delay']*second}
                if arm == 'overall':
                    entry.update(full_known_total=budget,
                                 full_known_shots_time=budget//5 if number == '5' else 0)
                    if number in ('5', '7'):
                        entry.update(single_reference_total=first+second,
                                     single_reference_shots_time=target_time+.5*(first+second))
                arms[arm][name] = entry
    return costs


def summary_check(rows, summary, phase):
    bootstrap = summary['bootstrap']
    seed = 153119 if phase == 'final' else 153129
    require(bootstrap['seed'] == seed and bootstrap['draws'] == 10000,
            'bootstrap seed or draws')
    equal(bootstrap['strata'], ['seed', 'J_bin', 'k_bin'], 'bootstrap strata')
    require(bootstrap['unit'] == 'entire state' and
            bootstrap['common_resamples'] == 'all methods, contrasts and budgets',
            'bootstrap unit or common resamples')
    groups = []
    for data in rows.values():
        loss = np.concatenate([np.column_stack([np.abs(data[f'b{b}_{m}']-data['truth'])
                                               for m in METHODS]) for b in BUDGETS], axis=1)
        for j in range(3):
            for k in range(3):
                mask = (data['strata'][:, 0] == j) & (data['strata'][:, 1] == k)
                require(mask.any(), 'empty bootstrap stratum')
                groups.append(loss[mask])
    rng = np.random.default_rng(seed)
    boot = np.empty((10000, 2*len(METHODS)))
    for start in range(0, 10000, 128):
        size = min(128, 10000-start)
        sample = np.zeros((size, boot.shape[1]))
        for group in groups:
            index = rng.integers(len(group), size=(size, len(group)))
            sample += group[index].mean(axis=1)
        boot[start:start+size] = sample/len(groups)
    for bi, budget in enumerate(BUDGETS):
        record = summary['budgets'][str(budget)]
        truth = np.concatenate([x['truth'] for x in rows.values()])
        pred = np.concatenate([np.column_stack([x[f'b{budget}_{m}'] for m in METHODS])
                               for x in rows.values()])
        flags = np.concatenate([np.column_stack([x[f'b{budget}_{m}_fallback'] for m in METHODS])
                                for x in rows.values()])
        loss = np.abs(pred-truth[:, None])
        samples = boot[:, bi*len(METHODS):(bi+1)*len(METHODS)]
        require(set(record['methods']) == set(METHODS), 'summary method set')
        for i, method in enumerate(METHODS):
            expected = {'n': len(truth), 'mae': float(loss[:, i].mean()),
                        'bias': float((pred[:, i]-truth).mean()),
                        'q90abs': float(np.quantile(loss[:, i], .9)),
                        'fallbacks': int(flags[:, i].sum()),
                        'mae_ci95': np.quantile(samples[:, i], [.025, .975]).tolist()}
            compare_tree(expected, record['methods'][method], f'{budget}/{method}')
        require(set(record['contrasts']) == {x[0] for x in CONTRASTS}, 'summary contrast set')
        for label, a, b in CONTRASTS:
            ai, bj = METHODS.index(a), METHODS.index(b)
            delta = samples[:, ai]-samples[:, bj]
            expected = {'estimate': float((loss[:, ai]-loss[:, bj]).mean()),
                        'ci95': np.quantile(delta, [.025, .975]).tolist()}
            if phase == 'final' and budget == 63000:
                expected['bonferroni_9_ci'] = np.quantile(delta, [.05/18, 1-.05/18]).tolist()
            compare_tree(expected, record['contrasts'][label], f'{budget}/{label}')
        for arm in ('overall', 'early', 'single'):
            entries = record['parameter_estimation'][arm]
            for group_name, groups_to_check in (
                ('overall', [(None, list(rows.values()))]),
                ('by_cohort', [(str(s), [d]) for s, d in rows.items()]),
                ('by_k_group', [(str(k), list(rows.values())) for k in range(3)]),
            ):
                for label, datasets in groups_to_check:
                    metrics = entries[group_name] if label is None else entries[group_name][label]
                    for par in ('J', 'k'):
                        errors, boundaries = [], []
                        for d in datasets:
                            mask = (d['strata'][:, 1] == int(label) if group_name == 'by_k_group'
                                    else np.ones(len(d['truth']), dtype=bool))
                            errors.append((d[f'b{budget}_{arm}_{par}_hat']-d[par])[mask])
                            boundaries.append(d[f'b{budget}_{arm}_{par}_boundary'][mask])
                        err = np.concatenate(errors)
                        expected = {'mae': float(np.abs(err).mean()), 'bias': float(err.mean()),
                                    'boundary_fraction': float(np.concatenate(boundaries).mean())}
                        compare_tree(expected, metrics[par], f'{budget}/{arm}/{group_name}/{par}')
        for seed_id, data in rows.items():
            for method in METHODS:
                close(record['cohort_mae'][str(seed_id)][method],
                      np.abs(data[f'b{budget}_{method}']-data['truth']).mean(), 'cohort MAE')
        for k in range(3):
            for method in METHODS:
                parts = [np.abs(data[f'b{budget}_{method}']-data['truth'])[data['strata'][:, 1] == k]
                         for data in rows.values()]
                close(record['k_group_mae'][str(k)][method], np.concatenate(parts).mean(), 'k group MAE')
    require(summary['primary'] == ('paid7_minus_full7 at B=63000' if phase == 'final' else None),
            'primary contrast')


def verify_final(root, phase, plan, plan_digest, existing):
    manifest = read_json(root, 'manifest.json')
    require(manifest['phase'] == phase and manifest['plan_sha256'] == plan_digest, phase+' plan hash')
    compare_tree(plan, manifest['plan'], phase+' plan')
    equal(manifest['seeds'], SEEDS[phase], phase+' seeds')
    equal(manifest['budgets'], BUDGETS, phase+' budgets')
    n = 96 if phase == 'final' else 32
    require(manifest['n_per_stratum_seed'] == n and manifest['g'] == .1 and
            manifest['theta'] == .2 and manifest['clock_intensity'] == 1 and
            manifest['reference_first_delay'] == .5, phase+' physical design')
    equal(manifest['counts_outcome_order'], ['++', '+-', '-+', '--'], phase+' outcomes')
    compare_tree(expected_costs(plan), manifest['allocation_and_shots_time'], phase+' allocations')
    expected_names = {f'seed_{seed}.npz' for seed in SEEDS[phase]}
    require(set(manifest['raw_sha256']) == expected_names, phase+' archive list')
    require(sha(file_in(root, 'summary.json')) == manifest['summary_sha256'], phase+' summary hash')
    rows = {}
    for seed in SEEDS[phase]:
        filename = f'seed_{seed}.npz'
        data = archive(root, filename, manifest['raw_sha256'][filename])
        identities = check_final_data(data, plan, n, grid=(phase == 'grid'), seed=seed)
        require(not (identities & existing), phase+' overlapping states')
        existing.update(identities)
        rows[seed] = data
    summary_check(rows, read_json(root, 'summary.json'), phase)
    return source_status(manifest['source_sha256'], manifest['bath_rate_source_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--final', type=Path)
    parser.add_argument('--grid', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if (args.final or args.grid) and not args.plan:
        parser.error('--final and --grid require --plan')
    if args.output.exists() or args.output.is_symlink():
        parser.error('output must be a new file')
    selected, ids, pilot_sources = verify_pilot(args.pilot)
    result = {'status': 'passed', 'pilot': {'selected': selected, 'sources': pilot_sources}}
    if args.plan:
        require(args.plan.is_file() and not args.plan.is_symlink(), 'missing or unsafe plan')
        plan = json.loads(args.plan.read_text())
        compare_tree(selected, plan, 'frozen plan versus pilot')
        digest = sha(args.plan)
        result['plan_sha256'] = digest
        for phase in ('final', 'grid'):
            path = getattr(args, phase)
            if path:
                result[phase] = {'sources': verify_final(path, phase, plan, digest, ids)}
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
