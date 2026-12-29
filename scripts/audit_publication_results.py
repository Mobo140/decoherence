"""Independently verify retained predictions, metrics and paired intervals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESULTS = Path('experiments/results')


def point_metrics(actual, predicted):
    error = predicted-actual
    total = np.sum((actual-actual.mean())**2)
    return dict(mae=float(np.abs(error).mean()),
                r2=float(1-np.sum(error**2)/total) if total > 1e-12 else 0.,
                bias=float(error.mean()),
                cost3=float((3*np.maximum(error, 0)+np.maximum(-error, 0)).mean()),
                overestimate_fraction=float((error > 0).mean()))


def paired_interval(actual, a, b, seed, n_boot=2000):
    difference = np.abs(a-actual)-np.abs(b-actual)
    indices = np.random.default_rng(seed).integers(0, len(actual), (n_boot, len(actual)))
    return float(difference.mean()), np.percentile(difference[indices].mean(axis=1), [2.5, 97.5])


def aggregate(rows, scenarios):
    output = {}
    for scenario in scenarios:
        selected = [r for r in rows if r.get('scenario') == scenario]
        seeds = sorted({r['physical_seed'] for r in selected})
        output[str(scenario)] = {}
        for arm in sorted({r['arm'] for r in selected}):
            output[str(scenario)][arm] = {}
            for metric in point_metrics(np.array([1., 2.]), np.array([1., 2.])):
                values = [np.mean([r[metric] for r in selected
                          if r['arm'] == arm and r['physical_seed'] == seed]) for seed in seeds]
                output[str(scenario)][arm][metric] = dict(mean=float(np.mean(values)),
                    physical_sd=float(np.std(values, ddof=1)))
    return output


def audit_study(root, single_qubit):
    result = json.loads((root/'results.json').read_text())
    records = []
    arrays = {}
    for row in result['summaries']:
        scenario = row.get('scenario')
        seed, model_seed = row['physical_seed'], row['model_seed']
        key = (scenario, seed, model_seed)
        if key not in arrays:
            prefix = f'{scenario}_' if single_qubit else ''
            with np.load(root/f'predictions_{prefix}{seed}_{model_seed}.npz') as ar:
                arrays[key] = {k: ar[k] for k in ar.files}
        data = arrays[key]
        assert not data['censored'].any(), 'This audit expects the observed-event final cohorts.'
        assert len(np.unique(data['trajectory_id'])) == len(data['crossing']) == 200
        assert np.all(data['times'] == (2. if single_qubit else 20.))
        scores = point_metrics(data['crossing'], data[row['arm']])
        for metric, value in scores.items():
            np.testing.assert_allclose(value, row[metric], atol=1e-12, rtol=0., err_msg=f'{key}/{row["arm"]}/{metric}')
        records.append(dict(row, **scores))
    checked = []
    for contrast in result['contrasts']:
        key = (contrast.get('scenario'), contrast['physical_seed'], contrast['model_seed'])
        data = arrays[key]
        a = contrast['a'] if single_qubit else 'large3200'
        b = contrast['b'] if single_qubit else contrast['other']
        delta, ci = paired_interval(data['crossing'], data[a], data[b], contrast['physical_seed'])
        np.testing.assert_allclose(delta, contrast['delta_mae'], atol=1e-12, rtol=0.)
        np.testing.assert_allclose(ci, contrast['ci95'], atol=1e-12, rtol=0.)
        checked.append(dict(scenario=key[0], physical_seed=key[1], model_seed=key[2], a=a, b=b,
                            delta_mae=delta, ci95=ci.tolist()))
    summaries = []
    for scenario, a, b in sorted({(str(x['scenario']), x['a'], x['b']) for x in checked}):
        rows = [x for x in checked if (str(x['scenario']), x['a'], x['b']) == (scenario, a, b)]
        summaries.append(dict(scenario=scenario, a=a, b=b, n=len(rows),
            below_zero=sum(x['ci95'][1] < 0 for x in rows),
            contains_zero=sum(x['ci95'][0] <= 0 <= x['ci95'][1] for x in rows),
            above_zero=sum(x['ci95'][0] > 0 for x in rows)))
    return dict(metric_rows_checked=len(records), intervals_checked=len(checked),
                aggregates=aggregate(records, ('A', 'B', 'C') if single_qubit else (None,)),
                contrast_counts=summaries, coverage=result['coverage'])


def audit():
    return dict(
        single_qubit=audit_study(RESULTS/'single_qubit_initial_window_20261213', True),
        kondo=audit_study(RESULTS/'kondo_initial_size_20261213', False),
        uncertainty='2000 paired trajectory bootstraps conditional on fitted networks; no multiplicity correction',
        no_new_training=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', type=Path, default=Path('notes/publication_numerical_audit_20261213.json'))
    args = parser.parse_args()
    result = audit()
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    for name in ('single_qubit', 'kondo'):
        print(name, result[name]['metric_rows_checked'], 'metric rows;', result[name]['intervals_checked'], 'intervals')


if __name__ == '__main__':
    main()
