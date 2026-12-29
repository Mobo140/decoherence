#!/usr/bin/env python3
"""Independently verify paired dimer evidence from frozen numerical arrays."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / 'experiments/results/dimer_readout_20261215'
ABS_TOL = 1e-10
REL_TOL = 1e-10


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_hash(value: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(json.dumps(value.shape).encode())
    h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def require(condition, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def checked_file_hashes(root: Path, expected: dict) -> int:
    for name, digest in expected.items():
        require((root/name).is_file() and file_hash(root/name) == digest,
                f'{root.name}: missing or changed archive {name}')
    return len(expected)


def provenance_hashes(root: Path, expected: dict) -> dict:
    """Report availability and drift independently of numerical agreement."""
    changed, missing = [], []
    for name, digest in expected.items():
        path = root / name
        if not path.is_file():
            missing.append(name)
        elif file_hash(path) != digest:
            changed.append(name)
    return {'checked': len(expected) - len(missing), 'changed': changed, 'missing': missing}


def paired_bootstrap(strata: list[np.ndarray], rng: np.random.Generator, *,
                     draws: int = 5000, weights: str = 'equal',
                     tails: tuple[float, float] = (.025, .975), block: int = 128) -> dict:
    """Independent whole-row bootstrap; per-stratum draw order matches runners.

    Blocks are traversed within each stratum, preserving the flattened RNG
    sequence of the original full 2-D draw without a large allocation.
    """
    require(bool(strata) and all(x.ndim == 1 and len(x) and np.isfinite(x).all() for x in strata),
            'empty or nonfinite bootstrap stratum')
    sizes = np.asarray([len(x) for x in strata])
    w = np.ones(len(strata)) if weights == 'equal' else sizes.astype(float)
    w /= w.sum()
    boot = np.zeros(draws)
    for data, weight in zip(strata, w):
        for first in range(0, draws, block):
            stop = min(first + block, draws)
            ids = rng.integers(0, len(data), size=(stop-first, len(data)))
            boot[first:stop] += weight * np.mean(data[ids], axis=1)
    return {'estimate': float(np.dot(w, [v.mean() for v in strata])),
            'interval': np.quantile(boot, tails).tolist(), 'n': int(sizes.sum()),
            'stratum_sizes': sizes.tolist(), 'draws': draws}


def agreement(calculated: dict, expected: dict, *, expected_n: int | None = None) -> dict:
    estimate = expected.get('estimate', expected.get('paired_delta_mae_free_minus_unit'))
    interval = expected.get('percentile_95', expected.get('paired_delta_percentile_95'))
    require(estimate is not None and interval is not None, 'saved paired result missing')
    ok_est = bool(np.isclose(calculated['estimate'], estimate, rtol=REL_TOL, atol=ABS_TOL))
    ok_ci = bool(np.allclose(calculated['interval'], interval, rtol=REL_TOL, atol=ABS_TOL))
    ok_n = expected_n is None or calculated['n'] == expected_n
    return {'estimate': ok_est, 'interval_95': ok_ci, 'n': bool(ok_n)}


def bonferroni(strata: list[np.ndarray], weights: str) -> dict:
    return paired_bootstrap(strata, np.random.default_rng(152669), draws=30000, weights=weights,
                            tails=(1/120, 119/120))


def validate_calibrated(root: Path) -> dict:
    manifest, summary = read_json(root/'manifest.json'), read_json(root/'summary.json')
    phase = manifest['phase']
    require(phase in ('pilot', 'final'), 'calibrated invalid phase')
    expected_seeds = [152601] if phase == 'pilot' else [152611, 152612, 152613]
    expected_budgets = [6300] if phase == 'pilot' else [6300, 63000, 189000]
    n = 16 if phase == 'pilot' else 128
    require(manifest['seeds'] == expected_seeds and manifest['budgets'] == expected_budgets
            and manifest['n_per_stratum_per_seed'] == n, 'calibrated protocol identity mismatch')
    hashes = checked_file_hashes(root, manifest['raw_archive_sha256'])
    require(set(manifest['raw_archive_sha256']) == {'control.npz', *[f'seed_{x}.npz' for x in expected_seeds]},
            'calibrated incomplete archive manifest')
    data = []
    expected_strata = np.repeat(np.array([(e, j, k) for e in range(2) for j in range(3) for k in range(3)]), n, axis=0)
    for seed in expected_seeds:
        d = load_npz(root/f'seed_{seed}.npz')
        require(np.array_equal(d['strata'], expected_strata) and np.array_equal(d['state_index'], np.tile(np.arange(n), 18)),
                f'calibrated {seed}: paired state identities invalid')
        require(d['truth'].shape == (18*n,) and np.isfinite(d['truth']).all(), 'calibrated truth invalid')
        for budget in expected_budgets:
            for method in ('five_gls', 'six_gls', 'seven_gls', 'nine_gls', 'three_pure'):
                x = d[f'prediction_b{budget}_{method}']
                require(x.shape == (18*n,) and np.isfinite(x).all(), f'calibrated prediction invalid: {method}')
            for design, cells in [('five', 5), ('six', 6), ('seven', 7), ('nine', 9), ('three', 3)]:
                c = d[f'counts_b{budget}_{design}']
                require(c.shape == (18*n, cells, 4) and np.issubdtype(c.dtype, np.integer)
                        and np.all(c >= 0) and np.all(c.sum(axis=-1) == budget//cells),
                        f'calibrated invalid {design} shot counts')
        data.append(d)
    output = {'phase': phase, 'archives_checked': hashes,
              'source_integrity': provenance_hashes(REPO, manifest['script_and_module_sha256']), 'comparisons': {}}
    for budget in expected_budgets:
        for ensemble, e in [('pure', 0), ('mixed', 1)]:
            for left in ('five_gls', 'six_gls', 'seven_gls', 'three_pure'):
                strata = []
                for d in data:
                    for j in range(3):
                        for k in range(3):
                            mask = np.all(d['strata'] == [e, j, k], axis=1)
                            truth = d['truth'][mask]
                            strata.append(np.abs(d[f'prediction_b{budget}_{left}'][mask]-truth)
                                          - np.abs(d[f'prediction_b{budget}_nine_gls'][mask]-truth))
                rng = np.random.default_rng(np.random.SeedSequence(152603, spawn_key=(30, budget, e)))
                result = paired_bootstrap(strata, rng)
                key = f'{ensemble}/{budget}/{left}-nine_gls'
                result['role'] = ('primary' if phase == 'final' and budget == 63000 and ensemble == 'mixed' and left == 'five_gls'
                                  else 'pilot_diagnostic' if phase == 'pilot' else 'secondary_descriptive')
                recorded_n = summary['metrics'][str(budget)]['ensemble'][ensemble][left]['n']
                baseline_n = summary['metrics'][str(budget)]['ensemble'][ensemble]['nine_gls']['n']
                require(recorded_n == result['n'] == baseline_n, f'calibrated saved n mismatch: {key}')
                if left == 'five_gls':
                    saved = summary['metrics'][str(budget)]['five_gls_minus_nine_gls'][ensemble]
                    result['agreement'] = agreement(result, saved, expected_n=len(expected_seeds)*9*n)
                    require(all(result['agreement'].values()), f'calibrated saved result mismatch: {key}')
                if result['role'] == 'primary':
                    result['bonferroni_98_333'] = bonferroni(strata, 'equal')
                output['comparisons'][key] = result
    return output


def validate_probe(root: Path) -> dict:
    config, saved = read_json(root/'config.json'), read_json(root/'metrics.json')
    phase = config['mode']
    require(phase in ('pilot', 'final'), 'probe invalid phase')
    seeds = [152621] if phase == 'pilot' else [152631, 152632, 152633]
    budgets = [6300] if phase == 'pilot' else [6300, 63000, 189000]
    n = 6 if phase == 'pilot' else 64
    require(config['seeds'] == seeds and config['budgets'] == budgets and config['n_per_J_ensemble_seed'] == n,
            'probe protocol identity mismatch')
    arrays = {}
    for name in ('cases.npz', 'observations.npz', 'forecasts.npz'):
        d = load_npz(root/name)
        require(set(d) == set(config['array_sha256'][name]), f'probe array inventory mismatch: {name}')
        for key, x in d.items():
            require(array_hash(x) == config['array_sha256'][name][key]
                    and list(x.shape) == config['array_shapes'][name][key], f'probe bad hash/shape: {name}:{key}')
        arrays[name] = d
    cases, obs, predictions = (arrays[x] for x in ('cases.npz', 'observations.npz', 'forecasts.npz'))
    N = len(seeds)*3*2*n
    ids = np.arange(N)
    require(all(np.array_equal(d['case_id'], ids) for d in (cases, obs, predictions)), 'probe unpaired case ids')
    expected = [(seed, j, e, i) for seed in seeds for j in (.4, .8, 1.2) for e in range(2) for i in range(n)]
    require(list(zip(cases['seed'], cases['J'], cases['ensemble'], cases['index'])) == expected, 'probe row identity mismatch')
    target, censor = cases['crossing'], cases['censored']
    require(target.shape == (N,2) and censor.shape == (N,2) and censor.dtype == bool
            and np.isfinite(target).all() and np.all((target >= 0) & (target <= 800))
            and np.all(target[censor] == 800), 'probe invalid truth/censor')
    forecasts = predictions['forecasts']
    require(forecasts.shape == (N,2,len(budgets),2,3), 'probe prediction shape')
    for bi, budget in enumerate(budgets):
        for name,cells in [('probe',1),('five',5),('nine',9)]:
            counts = obs[name][:,:,bi]
            shape = (N,2,4) if name == 'probe' else (N,2,cells,4)
            expected_shots = budget*2//5 if name == 'probe' else (budget-budget*2//5)//cells
            require(counts.shape == shape and np.issubdtype(counts.dtype,np.integer)
                    and np.all(counts >= 0) and np.all(counts.sum(axis=-1) == expected_shots),
                    f'probe missing/invalid {name} counts')
    result = {'phase': phase, 'arrays_checked': sum(len(v) for v in arrays.values()),
              'source_integrity': provenance_hashes(REPO, config['source_sha256']), 'comparisons': {}}
    for bi, budget in enumerate(budgets):
        for pi, path in enumerate(('constant','ou')):
            for di, design in enumerate(('five','nine')):
                for e, ensemble in enumerate(('mixed','pure')):
                    eligible = (cases['ensemble'] == e) & ~censor[:,pi]
                    pred = forecasts[:,pi,bi,di,:2]
                    require(np.isfinite(pred[eligible]).all(), 'probe nonfinite paired prediction; no silent exclusion')
                    strata = []
                    for seed in seeds:
                        for J in (.4,.8,1.2):
                            mask = eligible & (cases['seed'] == seed) & (cases['J'] == J)
                            if np.any(mask):
                                y = target[mask,pi]
                                strata.append(np.abs(pred[mask,0]-y)-np.abs(pred[mask,1]-y))
                    require(bool(strata), 'probe has no eligible events')
                    rng = np.random.default_rng(np.random.SeedSequence(152699, spawn_key=(991,)))
                    value = paired_bootstrap(strata, rng, weights='size')
                    key = f'{ensemble}/{path}/{budget}/{design}'
                    value['excluded_censored'] = int(np.count_nonzero((cases['ensemble'] == e) & censor[:,pi]))
                    value['role'] = ('primary' if phase == 'final' and ensemble == 'mixed' and path == 'ou' and budget == 63000 and design == 'five'
                                     else 'pilot_diagnostic' if phase == 'pilot' else 'secondary_descriptive')
                    record = saved['groups'][key+'/all']
                    value['agreement'] = agreement(value, record, expected_n=record['paired_n'])
                    require(all(value['agreement'].values()), f'probe saved result mismatch: {key}')
                    require(value['n'] + value['excluded_censored'] == record['n_cases'], 'probe hidden exclusions')
                    if value['role'] == 'primary':
                        value['bonferroni_98_333'] = bonferroni(strata, 'size')
                    result['comparisons'][key] = value
    return result


def validate_window(root: Path, *, allow_legacy_pilot: bool = False) -> dict:
    manifest, saved = read_json(root/'manifest.json'), read_json(root/'summary.json')
    phase = manifest['phase']
    require(phase in ('pilot','final'), 'window invalid phase')
    seeds = [152641] if phase == 'pilot' else [152651,152652,152653]
    n = 32 if phase == 'pilot' else 200
    require(manifest['seeds'] == seeds and manifest['n_per_seed'] == n, 'window protocol identity mismatch')
    require(set(manifest['raw_sha256']) == {f'seed_{seed}.npz' for seed in seeds}, 'window missing archives')
    hashes = checked_file_hashes(root, manifest['raw_sha256'])
    strata = {'mean_individual_loss': [], 'prediction_ensemble': [], 'original_slope': []}
    exclusions = []
    for seed in seeds:
        d = load_npz(root/f'seed_{seed}.npz')
        require(np.array_equal(d['case_id'], np.arange(n)), f'window {seed}: unpaired case ids')
        require(d['counts'].shape == (n,20,9,4) and np.issubdtype(d['counts'].dtype,np.integer)
                and np.all(d['counts'] >= 0) and np.all(d['counts'].sum(axis=-1) == 1000), 'window shot counts')
        require(d['window'].shape == (n,20,15) and np.isfinite(d['window']).all(), 'window inputs invalid')
        defined, censored, truth = d['continuous_defined'], d['continuous_censored'], d['continuous']
        require(defined.shape == (n,) and censored.shape == (n,) and defined.dtype == bool and censored.dtype == bool
                and truth.shape == (n,) and np.all(np.isfinite(truth[defined]))
                and np.all(np.isnan(truth[~defined])) and not np.any(censored & ~defined)
                and np.all(truth[censored] == 800)
                and np.array_equal(d['continuous_undefined'], ~defined)
                and np.array_equal(d['continuous_early'], defined & ~censored & (truth <= 20)),
                'window label flags invalid')
        mask = defined & ~censored
        require(np.any(mask), 'window no eligible events')
        require(d['large3200'].shape == (n,3) and d['window_fit'].shape == (n,)
                and d['physics_large'].shape == (n,), 'window prediction shape invalid')
        require(all(np.isfinite(d[k][mask]).all() for k in ('large3200','window_fit','physics_large')),
                'window nonfinite paired prediction; no silent exclusion')
        y = truth[mask]
        loss = np.abs(d['window_fit'][mask]-y)
        ensemble = d['large3200'][mask]
        strata['mean_individual_loss'].append(loss-np.mean(np.abs(ensemble-y[:,None]),axis=1))
        strata['prediction_ensemble'].append(loss-np.abs(ensemble.mean(axis=1)-y))
        strata['original_slope'].append(loss-np.abs(d['physics_large'][mask]-y))
        exclusions.append({'seed': seed, 'censored': int(censored.sum()), 'undefined': int((~defined).sum()), 'eligible': int(mask.sum())})
        require(int(mask.sum()) == saved['targets']['continuous']['per_seed'][str(seed)]['joint_n'], 'window hidden exclusions')
    results = {}
    for name, values in strata.items():
        value = paired_bootstrap(values,np.random.default_rng(152659))
        section = saved['targets']['continuous']
        record = (section['paired_window_fit_minus_large_mean_loss'] if name == 'mean_individual_loss'
                  else section.get('secondary_contrasts', {}).get('window_fit_minus_'+name))
        if record is None:
            require(name != 'mean_individual_loss' and phase == 'pilot' and allow_legacy_pilot,
                    f'window saved contrast missing: {name}')
            value['agreement'] = {'status': 'not_recorded_in_saved_summary'}
        else:
            value['agreement'] = agreement(value, record, expected_n=sum(x['eligible'] for x in exclusions))
            require(all(value['agreement'].values()), f'window saved result mismatch: {name}')
        value['role'] = 'primary' if name == 'mean_individual_loss' and phase == 'final' else ('pilot_diagnostic' if phase == 'pilot' else 'secondary_descriptive')
        if value['role'] == 'primary':
            value['bonferroni_98_333'] = bonferroni(values, 'equal')
        results[name] = value
    source = provenance_hashes(REPO, manifest.get('source_sha256', {}))
    checkpoint_root = REPO/'experiments/results/kondo_initial_size_20261213'
    checkpoints = provenance_hashes(checkpoint_root, manifest.get('checkpoint_sha256', {}))
    return {'phase': phase, 'archives_checked': hashes, 'source_integrity': source,
            'checkpoint_integrity': checkpoints, 'exclusions': exclusions, 'comparisons': results}


def verify(root: Path, phase: str, window_dir: Path | None = None,
           allow_legacy_pilot: bool = False) -> dict:
    suffix = '_pilot' if phase == 'pilot' else ''
    targets = [('calibrated', root/f'calibrated{suffix}', validate_calibrated),
               ('probe', root/f'probe{suffix}', validate_probe),
               ('window', window_dir or root/f'window{suffix}',
                lambda path: validate_window(path, allow_legacy_pilot=allow_legacy_pilot))]
    report = {'phase': phase, 'tolerances': {'absolute': ABS_TOL, 'relative': REL_TOL},
              'assumptions': ['Bootstrap resamples complete paired cases within declared strata; calibrated and window strata are equally weighted, probe strata are weighted by eligible case count.',
                  'The 98.333% intervals are Bonferroni sensitivity intervals for the three prespecified primary contrasts; they are not computed for pilot budgets.',
                  'Hashes verify agreement with local manifests, not authenticity. Invalid or missing paired forecasts are errors; censored and undefined targets are excluded and reported.'], 'studies': {}}
    for name, path, validator in targets:
        if not path.is_dir():
            report['studies'][name] = {'status': 'unavailable', 'path': str(path)}
            continue
        try:
            value = validator(path)
            require(value['phase'] == phase, f'{name} phase mismatch')
            provenance = [value[key] for key in ('source_integrity', 'checkpoint_integrity') if key in value]
            drift = any(item['changed'] or item['missing'] for item in provenance)
            report['studies'][name] = {'status': 'drift' if drift else 'verified',
                                       'numerical_status': 'verified', **value}
        except (ValueError, KeyError, OSError, TypeError) as exc:
            report['studies'][name] = {'status': 'failed', 'error': str(exc)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--phase', choices=('pilot','final'), required=True)
    parser.add_argument('--window-dir', type=Path, help='optional independent window study directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-legacy-window-pilot', action='store_true',
                        help='allow missing secondary contrast records in a legacy pilot only')
    args = parser.parse_args()
    if (args.output.resolve().is_relative_to((REPO/'experiments/results').resolve())
            or args.output.resolve().is_relative_to(args.root.resolve())):
        parser.error('output must be outside experiments/results')
    if args.allow_legacy_window_pilot and args.phase != 'pilot':
        parser.error('--allow-legacy-window-pilot applies only to pilot')
    report = verify(args.root, args.phase, args.window_dir, args.allow_legacy_window_pilot)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if any(v['status'] != 'verified' for v in report['studies'].values()):
        parser.exit(1, 'one or more evidence checks failed, drifted, or are unavailable; see report\n')


if __name__ == '__main__':
    main()
