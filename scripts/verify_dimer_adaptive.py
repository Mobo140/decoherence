#!/usr/bin/env python3
"""Read-only validation of the adaptive dimer study and optional four-study sensitivity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.verify_dimer_evidence import (agreement, checked_file_hashes, load_npz,
    paired_bootstrap, provenance_hashes, read_json, require,
    validate_calibrated, validate_probe, validate_window)
from src.evaluation.dimer_allocation import choose_allocation
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT/'experiments/results/dimer_readout_20261215'
JS = (.4, .8, 1.2)
KS = (0., .5, 1.)
DESIGNS = ('seven', 'nine')
POLICIES = ('adaptive', 'prior', 'uniform')
CONTRASTS = (('seven_adaptive','seven_prior'), ('seven_adaptive','seven_uniform'),
             ('seven_adaptive','nine_prior'), ('seven_adaptive','nine_uniform'),
             ('seven_adaptive','nine_adaptive'), ('nine_prior','nine_uniform'))


def expected_states(seed: int, j: int, k: int, n: int, training: bool) -> np.ndarray:
    """Regenerate the keyed mixed-state stream independently from runner code."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(10 if training else 11, 1, j, k)))
    z = rng.standard_normal((n,4,4)) + 1j*rng.standard_normal((n,4,4))
    rho = z @ z.swapaxes(-1,-2).conj()
    return rho / np.trace(rho, axis1=-2, axis2=-1)[:,None,None]


def pilot_totals(budget: int, cells: int) -> np.ndarray:
    amount = budget//5
    totals = np.full(cells, amount//cells, dtype=int)
    totals[:amount % cells] += 1
    return totals


def uniform_totals(budget: int, cells: int) -> np.ndarray:
    totals = np.full(cells, budget//cells, dtype=int)
    totals[:budget % cells] += 1
    return totals


def targets(states: np.ndarray, rates) -> np.ndarray:
    energy = ENERGY_BASIS.conj().T @ states @ ENERGY_BASIS
    return threshold_time(coherence_coordinates(energy), rates)


def close(actual, expected, message: str) -> float:
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all(), message)
    error = float(np.max(np.abs(actual-expected), initial=0))
    require(np.allclose(actual, expected, rtol=1e-9, atol=1e-8), f'{message}; max error {error}')
    return error


def replay_predictions(measurement, rates, counts: np.ndarray, median: float) -> tuple[np.ndarray, np.ndarray]:
    """Reapply GLS and the frozen root rule, evaluating all rows in a batch."""
    coordinates = measurement.estimate(counts, method='gls')
    good = np.isfinite(coordinates).all(axis=-1) & (np.max(np.abs(coordinates), axis=-1) > 1e-12)
    result = np.full(len(coordinates), median)
    if np.any(good):
        indices = np.flatnonzero(good)
        roots = threshold_time(coordinates[good], rates)
        valid = np.isfinite(roots) & (roots > 0)
        result[indices[valid]] = roots[valid]
        good[indices[~valid]] = False
    return result, ~good


def replay_allocation(measurement, rates, first: np.ndarray, budget: int) -> tuple[np.ndarray, str]:
    """Reapply the declared first-stage optimizer and its safety fallback."""
    cells = len(first)
    pilot = pilot_totals(budget, cells)
    uniform = uniform_totals(budget, cells)
    try:
        a = choose_allocation(measurement, rates, first.copy(), budget)
        total, status = np.asarray(a.total_counts), str(a.status)
        if (status != 'optimized' and not status.startswith('uniform_fallback')):
            raise ValueError('invalid allocation status')
        if status.startswith('uniform_fallback') and not np.array_equal(total, uniform):
            raise ValueError('fallback plan must be uniform')
        if (total.shape != pilot.shape or not np.isfinite(total).all() or np.any(total != np.rint(total))
                or np.any(total < pilot) or total.sum() != budget):
            raise ValueError('invalid planned totals')
        return total.astype(int), status
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return uniform, f'uniform_fallback: adaptive: {exc}'


def family_interval(strata: list[np.ndarray], weights: str = 'equal') -> dict:
    return paired_bootstrap(strata, np.random.default_rng(152669), draws=30000,
                            weights=weights, tails=(.00625, .99375))


def verify_adaptive(root: Path, phase: str) -> dict:
    manifest, summary = read_json(root/'manifest.json'), read_json(root/'summary.json')
    seeds = [152701] if phase == 'pilot' else [152711,152712,152713]
    n = 12 if phase == 'pilot' else 96
    budgets = [63000,6300]
    require(manifest['phase'] == phase and manifest['seeds'] == seeds
            and manifest['n_per_stratum'] == n and manifest['budgets'] == budgets
            and manifest['library_seed'] == 152702 and manifest['library_n_per_stratum'] == 512
            and manifest['bootstrap_seed'] == 152719 and manifest['bootstrap_resamples'] == 5000,
            'adaptive protocol identity mismatch')
    require(152702 not in seeds and manifest['stream_tags']['library_states'] != manifest['stream_tags']['study_states'],
            'library and study stream identities overlap')
    files = {'library.npz', *[f'seed_{seed}.npz' for seed in seeds]}
    require(set(manifest['raw_sha256']) == files, 'archive inventory mismatch')
    count_hashes = checked_file_hashes(root, manifest['raw_sha256'])
    library = load_npz(root/'library.npz')
    strata = np.array([(j,k) for j in range(3) for k in range(3)])
    require(np.array_equal(library['strata'], strata) and library['states'].shape == (9,512,4,4)
            and library['truth'].shape == (9,512) and np.isfinite(library['truth']).all()
            and np.array_equal(library['median'], np.median(library['truth'],axis=1)), 'library shape or median invalid')
    for design in DESIGNS:
        cells = 7 if design == 'seven' else 9
        for budget in budgets:
            suffix = f'{design}_b{budget}'
            plans, status = library[f'plan_{suffix}'], library[f'status_{suffix}']
            pilot, uniform = pilot_totals(budget, cells), uniform_totals(budget, cells)
            require(plans.shape == (9,cells) and np.issubdtype(plans.dtype,np.integer)
                    and status.shape == (9,) and np.all(plans >= pilot)
                    and np.all(plans.sum(-1) == budget), 'library prior plans invalid')
            for i, label in enumerate(status):
                require(str(label) == 'optimized' or str(label).startswith('uniform_fallback'),
                        'library prior status invalid')
                if str(label).startswith('uniform_fallback'):
                    require(np.array_equal(plans[i], uniform), 'library prior fallback is not uniform')
    library_hashes = set()
    library_error = 0.
    for i, (j,k) in enumerate(strata):
        expected = expected_states(152702, int(j), int(k), 512, True)
        require(np.allclose(library['states'][i], expected, rtol=0, atol=1e-14), 'library RNG replay mismatch')
        library_hashes.update(np.ascontiguousarray(state).tobytes() for state in expected)
        rates = dimer_rates(JS[j],.1,.2,KS[k])
        library_error = max(library_error, close(targets(expected,rates), library['truth'][i], 'library truth mismatch'))
    rows = {}
    max_truth_error = max_pred_error = 0.
    replay_count = 0
    for seed in seeds:
        d = load_npz(root/f'seed_{seed}.npz')
        require(np.array_equal(d['strata'], np.repeat(strata,n,axis=0))
                and np.array_equal(d['state_index'], np.tile(np.arange(n),9))
                and d['states'].shape == (9*n,4,4) and d['truth'].shape == (9*n,)
                and np.isfinite(d['truth']).all() and np.all(d['truth'] > 0), 'state identity/label invalid')
        for si,(j,k) in enumerate(strata):
            sl = slice(si*n,(si+1)*n)
            expected = expected_states(seed,int(j),int(k),n,False)
            require(np.allclose(d['states'][sl], expected, rtol=0, atol=1e-14), 'test RNG replay mismatch')
            require(not any(np.ascontiguousarray(x).tobytes() in library_hashes for x in expected), 'library/test state overlap')
            rates = dimer_rates(JS[j],.1,.2,KS[k])
            max_truth_error = max(max_truth_error, close(targets(expected,rates),d['truth'][sl],'test truth mismatch'))
            for design in DESIGNS:
                measurement = build_measurement_map(rates,protocol_cells(design))
                cells = len(measurement.cells)
                for budget in budgets:
                    suffix = f'{design}_b{budget}'
                    first, pooled, plans, status, pred, fallback = (d[f'{key}_{suffix}'][sl] for key in
                        ('stage1','pooled','plans','allocation_status','prediction','forecast_fallback'))
                    pilot, uniform = pilot_totals(budget,cells), uniform_totals(budget,cells)
                    require(first.shape == (n,cells,4) and pooled.shape == (n,3,cells,4)
                            and plans.shape == (n,3,cells) and pred.shape == (n,3) and fallback.shape == (n,3)
                            and status.shape == (n,3) and fallback.dtype == bool
                            and all(np.issubdtype(x.dtype,np.integer) for x in (first,pooled,plans))
                            and np.all(first >= 0) and np.all(pooled >= first[:,None])
                            and np.all(first.sum(-1) == pilot) and np.array_equal(pooled.sum(-1), plans)
                            and np.all(plans >= pilot) and np.all(plans.sum(-1) == budget)
                            and np.isfinite(pred).all(), f'counts, plans or forecasts invalid: {suffix}')
                    fixed, fixed_status = library[f'plan_{suffix}'][si], str(library[f'status_{suffix}'][si])
                    require(np.all(plans[:,1] == fixed) and np.all(plans[:,2] == uniform)
                            and np.all(status[:,1] == fixed_status) and np.all(status[:,2] == 'uniform'),
                            'prior/uniform plan mismatch')
                    require(all(str(x) == 'optimized' or str(x).startswith('uniform_fallback') for x in status[:,0]),
                            'invalid adaptive status')
                    fallback_alloc = np.array([str(x).startswith('uniform_fallback') for x in status[:,0]])
                    require(np.all(plans[fallback_alloc,0] == uniform), 'adaptive fallback is not uniform')
                    for i in (0,n-1):
                        replayed, replay_status = replay_allocation(measurement,rates,first[i],budget)
                        require(np.array_equal(replayed,plans[i,0]) and replay_status == status[i,0],
                                f'adaptive allocation replay mismatch: {seed}/{si}/{suffix}/{i}')
                        replay_count += 1
                    for policy in range(3):
                        recomputed, flags = replay_predictions(measurement,rates,pooled[:,policy],float(library['median'][si]))
                        max_pred_error = max(max_pred_error,close(recomputed,pred[:,policy],'GLS prediction mismatch'))
                        require(np.array_equal(flags,fallback[:,policy]), 'forecast fallback mismatch')
        rows[seed] = d
    report = {'phase': phase, 'archives_checked': count_hashes,
              'source_integrity': provenance_hashes(ROOT,manifest['source_sha256']),
              'library_seed': 152702, 'library_test_streams_disjoint': True,
              'library_truth_max_error': library_error, 'test_truth_max_error': max_truth_error,
              'prediction_max_error': max_pred_error, 'allocations_replayed': replay_count,
              'cases': len(seeds)*9*n, 'comparisons': {}}
    for budget in budgets:
        losses = {}
        for design in DESIGNS:
            for pi, policy in enumerate(POLICIES):
                groups = []
                for seed in seeds:
                    d = rows[seed]
                    for si in range(9):
                        sl = slice(si*n,(si+1)*n)
                        groups.append(np.abs(d[f'prediction_{design}_b{budget}'][sl,pi]-d['truth'][sl]))
                losses[f'{design}_{policy}'] = groups
        for a,b in CONTRASTS:
            deltas = [left-right for left,right in zip(losses[a],losses[b])]
            result = paired_bootstrap(deltas,np.random.default_rng(152719))
            aggregate = summary[str(budget)]['aggregate']
            require(aggregate[a]['n'] == aggregate[b]['n'] == result['n'],
                    f'summary case count mismatch: {budget}/{a}-{b}')
            record = summary[str(budget)]['contrasts'][f'{a}_minus_{b}']
            result['agreement'] = agreement(result,record,expected_n=9*n*len(seeds))
            require(all(result['agreement'].values()), f'summary mismatch: {budget}/{a}-{b}')
            if budget == 63000 and (a,b) == CONTRASTS[0]:
                result['bonferroni_98_75'] = family_interval(deltas)
            report['comparisons'][f'{budget}/{a}_minus_{b}'] = result
    return report


def verify_family(root: Path, phase: str, adaptive: dict) -> dict:
    """Four prespecified contrasts with a common separate 30,000-draw stream."""
    suffix = '_pilot' if phase == 'pilot' else ''
    report = {'phase': phase, 'draws': 30000, 'seed': 152669,
              'interval': '98.75% percentile, two-sided Bonferroni for four primary questions',
              'interpretation': 'pilot estimates are diagnostic only' if phase == 'pilot' else 'cross-study sensitivity',
              'studies': {}}
    adaptive_key = '63000/seven_adaptive_minus_seven_prior'
    if adaptive.get('status') == 'failed':
        report['studies']['adaptive'] = {'status': 'failed', 'error': adaptive.get('error')}
    else:
        report['studies']['adaptive'] = {
            'status': adaptive.get('status', 'verified'),
            **adaptive['comparisons'][adaptive_key]['bonferroni_98_75'],
        }
    # A and B have no 63,000-budget pilot; do not substitute a stress budget.
    for name in ('calibrated','probe','window'):
        folder = root/f'{name}{suffix}'
        if not folder.is_dir():
            report['studies'][name] = {'status': 'unavailable'}
            continue
        if phase == 'pilot' and name != 'window':
            report['studies'][name] = {'status': 'primary_budget_not_in_pilot'}
            continue
        try:
            validator = {'calibrated':validate_calibrated,'probe':validate_probe,'window':validate_window}[name]
            checked = validator(folder)
            require(checked['phase'] == phase, 'cross-study phase mismatch')
            for key in ('source_integrity','checkpoint_integrity'):
                provenance = checked.get(key, {})
                require(not provenance.get('changed') and not provenance.get('missing'), f'{name} provenance drift')
            values = []
            weights = 'equal'
            if name == 'calibrated':
                manifest = read_json(folder/'manifest.json')
                n = manifest['n_per_stratum_per_seed']
                for seed in manifest['seeds']:
                    d = load_npz(folder/f'seed_{seed}.npz')
                    for j in range(3):
                        for k in range(3):
                            mask = np.all(d['strata'] == [1,j,k],axis=1)
                            require(mask.sum() == n, 'calibrated family stratum incomplete')
                            t = d['truth'][mask]
                            values.append(np.abs(d['prediction_b63000_five_gls'][mask]-t)
                                          -np.abs(d['prediction_b63000_nine_gls'][mask]-t))
            elif name == 'probe':
                c, p = load_npz(folder/'cases.npz'), load_npz(folder/'forecasts.npz')
                config = read_json(folder/'config.json')
                bi = config['budgets'].index(63000)
                for seed in config['seeds']:
                    for J in JS:
                        mask = (c['seed'] == seed) & (c['J'] == J) & (c['ensemble'] == 0) & ~c['censored'][:,1]
                        if np.any(mask):
                            t = c['crossing'][mask,1]
                            pred = p['forecasts'][mask,1,bi,0,:2]
                            values.append(np.abs(pred[:,0]-t)-np.abs(pred[:,1]-t))
                weights = 'size'
            else:
                manifest = read_json(folder/'manifest.json')
                for seed in manifest['seeds']:
                    d = load_npz(folder/f'seed_{seed}.npz')
                    mask = d['continuous_defined'] & ~d['continuous_censored']
                    t = d['continuous'][mask]
                    values.append(np.abs(d['window_fit'][mask]-t)
                        -np.mean(np.abs(d['large3200'][mask]-t[:,None]),axis=1))
            report['studies'][name] = {'status':'verified', **family_interval(values, weights)}
        except (ValueError, KeyError, OSError, TypeError) as exc:
            report['studies'][name] = {'status':'failed', 'error':str(exc)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--phase', choices=('pilot','final'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--family-output', type=Path, help='optional separate four-study sensitivity JSON')
    args = parser.parse_args()
    for output in (args.output, args.family_output):
        if output is not None and (output.resolve().is_relative_to((ROOT/'experiments/results').resolve())
                                   or output.resolve().is_relative_to(args.root.resolve())):
            parser.error('output must be outside results')
    if args.family_output and args.family_output.resolve() == args.output.resolve():
        parser.error('outputs must be distinct')
    # Exclusive open prevents replacing any existing evidence or report.
    with args.output.open('x') as out:
        try:
            folder = args.root/('adaptive_pilot' if args.phase == 'pilot' else 'adaptive')
            report = verify_adaptive(folder,args.phase)
            provenance = report['source_integrity']
            report['status'] = 'drift' if provenance['changed'] or provenance['missing'] else 'verified'
            report['assumptions'] = [
                'A saved pooled count includes the common first-stage count; archived arrays cannot independently prove the random streams were independent.',
                'Hashes compare with local manifests, not signatures. Allocation replay uses the declared optimizer, not a second optimization implementation.',
                'No model prediction rows or truth values were excluded; all stored truth and GLS forecasts were recomputed.'
            ]
        except (ValueError, KeyError, OSError, TypeError) as exc:
            report = {'status':'failed','error':str(exc)}
        out.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    family_incomplete = False
    if args.family_output:
        with args.family_output.open('x') as out:
            family = verify_family(args.root,args.phase,report)
            out.write(json.dumps(family,indent=2,allow_nan=False)+'\n')
        allowed = {'verified'}
        if args.phase == 'pilot':
            allowed.add('primary_budget_not_in_pilot')
        family_incomplete = any(v.get('status') not in allowed for v in family['studies'].values())
    if report['status'] != 'verified' or family_incomplete:
        parser.exit(1,'adaptive or family evidence is incomplete or drifted; see report\n')


if __name__ == '__main__':
    main()
