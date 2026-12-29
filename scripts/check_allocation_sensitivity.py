#!/usr/bin/env python3
"""Exploratory post-result sensitivity for the frozen adaptive allocation study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.dimer_adaptive import validated_arrays
from scripts.verify_dimer_evidence import file_hash, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / 'experiments/results/dimer_readout_20261215/adaptive'
CELLS = ('XY', 'YX', 'YZ', 'ZY', 'ZX', 'XZ', 'UV')
GROUPS = {
    'all': (0, 1, 2), 'k=0': (0,), 'k=0.5': (1,),
    'k=1': (2,), 'k<1': (0, 1),
}


def count_status(values: np.ndarray) -> dict:
    names, counts = np.unique(values.astype(str), return_counts=True)
    return {str(k): int(v) for k, v in zip(names, counts)}


def group_statistics(strata: list[dict], budget: int) -> dict:
    """Compute paired state-level summaries and equal-stratum bootstrap."""
    if not strata or any(len(row['truth']) == 0 for row in strata):
        raise ValueError('missing or empty stratum')
    truth = np.concatenate([r['truth'] for r in strata])
    adaptive = np.concatenate([r['adaptive'] for r in strata])
    prior = np.concatenate([r['prior'] for r in strata])
    if (not np.isfinite(truth).all() or np.any(truth <= 0)
            or not np.isfinite(adaptive).all() or not np.isfinite(prior).all()):
        raise ValueError('invalid truth or missing paired prediction')
    ea, ep = np.abs(adaptive - truth), np.abs(prior - truth)
    loss_strata = []
    relative_strata = []
    for row in strata:
        t = row['truth']
        delta = np.abs(row['adaptive'] - t)-np.abs(row['prior'] - t)
        loss_strata.append(delta)
        relative_strata.append(delta / t)
    bootstrap = {}
    for key, values in [('mae_delta', loss_strata), ('relative_mae_delta', relative_strata)]:
        bootstrap[key] = paired_bootstrap(values, np.random.default_rng(152749), draws=5000)
    fractions = np.concatenate([r['plans'] for r in strata], axis=0) / budget
    if (fractions.shape[1:] != (2, 7)
            or not np.allclose(fractions.sum(axis=-1), 1, rtol=0, atol=1e-12)):
        raise ValueError('invalid allocation shares')
    shares = {}
    for i, cell in enumerate(CELLS):
        shares[cell] = {}
        for pi, policy in enumerate(('adaptive', 'prior')):
            vals = fractions[:, pi, i]
            shares[cell][policy] = {'median': float(np.median(vals)),
                                    'p10': float(np.quantile(vals, .1)), 'p90': float(np.quantile(vals, .9))}
        diff = fractions[:, 0, i]-fractions[:, 1, i]
        shares[cell]['adaptive_minus_prior'] = {'median': float(np.median(diff)),
                                                'p10': float(np.quantile(diff, .1)), 'p90': float(np.quantile(diff, .9))}
    return {'n': len(truth),
            'adaptive': {'mae': float(ea.mean()), 'mean_relative_absolute_error': float(np.mean(ea / truth)),
                         'median_absolute_error': float(np.median(ea))},
            'prior': {'mae': float(ep.mean()), 'mean_relative_absolute_error': float(np.mean(ep / truth)),
                      'median_absolute_error': float(np.median(ep))},
            'paired_bootstrap': bootstrap,
            'raw_state_wins': {'adaptive': int((ea < ep).sum()), 'prior': int((ea > ep).sum()),
                               'ties': int((ea == ep).sum()), 'adaptive_win_rate': float(np.mean(ea < ep))},
            'allocation_status': {policy: count_status(np.concatenate([r['status'][:, pi] for r in strata]))
                                  for pi, policy in enumerate(('adaptive', 'prior'))},
            'forecast_fallbacks': {policy: int(sum(r['fallback'][:, pi].sum() for r in strata))
                                   for pi, policy in enumerate(('adaptive', 'prior'))},
            'allocation_shares': shares}


def collect_strata(rows: dict, budget: int, n: int, seeds: list[int]) -> list[dict]:
    """Keep every state and preserve the original seed/J/k identity."""
    result = []
    for seed in seeds:
        if seed not in rows:
            raise ValueError(f'missing realization {seed}')
        data = rows[seed]
        for j in range(3):
            for k in range(3):
                mask = (data['strata'][:, 0] == j) & (data['strata'][:, 1] == k)
                if mask.sum() != n or not np.array_equal(data['state_index'][mask], np.arange(n)):
                    raise ValueError(f'missing or reordered stratum {seed}/{j}/{k}')
                pred = data[f'prediction_seven_b{budget}'][mask]
                plans = data[f'plans_seven_b{budget}'][mask]
                status = data[f'allocation_status_seven_b{budget}'][mask]
                fallback = data[f'forecast_fallback_seven_b{budget}'][mask]
                if (pred.shape != (n, 3) or plans.shape != (n, 3, 7)
                        or status.shape != (n, 3) or fallback.shape != (n, 3)):
                    raise ValueError('missing prediction, plan, status or fallback')
                result.append({'seed': seed, 'j': j, 'k': k, 'truth': data['truth'][mask],
                               'adaptive': pred[:, 0], 'prior': pred[:, 1], 'plans': plans[:, :2],
                               'status': status[:, :2], 'fallback': fallback[:, :2]})
    return result


def analyze(manifest: dict, rows: dict) -> dict:
    if manifest['phase'] != 'final' or manifest['seeds'] != [152711, 152712, 152713]:
        raise ValueError('this retrospective analysis requires the frozen final study')
    if (manifest.get('k') != [0.0, 0.5, 1.0]
            or manifest.get('policies') != ['adaptive', 'prior', 'uniform']):
        raise ValueError('unexpected k or policy ordering')
    if (manifest.get('designs') != ['seven', 'nine']
            or manifest.get('J') != [0.4, 0.8, 1.2]):
        raise ValueError('unexpected design or J ordering')
    seeds, n = manifest['seeds'], manifest['n_per_stratum']
    if set(rows) != set(seeds):
        raise ValueError('realization inventory mismatch')
    output = {'scope': 'Exploratory retrospective sensitivity after observing the study effect; no subgroup is confirmatory.',
              'definitions': {'loss_delta': 'adaptive absolute error minus prior absolute error',
                  'relative_loss_delta': 'loss_delta divided by true threshold',
                  'signed_improvement': 'prior absolute error minus adaptive absolute error',
                  'contribution': 'sum of signed improvement within k group divided by total number of cases',
                  'contribution_fraction': 'group signed improvement divided by overall signed improvement; unstable near zero',
                  'ties': 'exact equality of absolute losses; adaptive win rate includes ties in denominator',
                  'shares': 'simultaneous per-state planned total shots divided by budget; cell axes are ordered as declared',
                  'k_one': ('at k=1 the threshold is independent of J for a fixed state in the chosen energy basis '
                            'and a unit clock: d=u=0, q=c*theta, lambda_s=lambda_1=q, lambda_2=3q'),
                  'bootstrap': '5000 paired whole-state draws, equally weighted by seed/J/k strata, RNG 152749'},
              'budgets': {}}
    for budget in (63000, 6300):
        strata = collect_strata(rows, budget, n, seeds)
        grouped = {}
        for group, k_indices in GROUPS.items():
            selected = [s for s in strata if s['k'] in k_indices]
            grouped[group] = {'all_seeds': group_statistics(selected, budget),
                              'by_seed': {str(seed): group_statistics([s for s in selected if s['seed'] == seed], budget)
                                          for seed in seeds}}
        total = sum(np.sum(np.abs(s['prior']-s['truth'])-np.abs(s['adaptive']-s['truth'])) for s in strata)
        total_n = sum(len(s['truth']) for s in strata)
        contributions = {}
        for group, indices in [('k=0',(0,)),('k=0.5',(1,)),('k=1',(2,)),('k<1',(0,1))]:
            value = sum(np.sum(np.abs(s['prior']-s['truth'])-np.abs(s['adaptive']-s['truth']))
                        for s in strata if s['k'] in indices)
            contributions[group] = {'signed_improvement_per_overall_case': float(value / total_n),
                                    'fraction_of_overall_signed_improvement': float(value / total) if abs(total) > 1e-12 else None}
        output['budgets'][str(budget)] = {'groups': grouped,
            'overall_signed_improvement_per_case': float(total / total_n), 'contributions': contributions}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.output.resolve().is_relative_to((ROOT / 'experiments/results').resolve())
            or args.output.resolve().is_relative_to(args.root.resolve())):
        parser.error('output must be outside results')
    manifest, _, rows = validated_arrays(args.root)
    result = analyze(manifest, rows)
    result['input_sha256'] = {'manifest.json': file_hash(args.root / 'manifest.json'), **manifest['raw_sha256']}
    with args.output.open('x') as out:
        out.write(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
