#!/usr/bin/env python3
"""Read-only audit of the two frozen initial-window studies (no model loading)."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import tarfile
from itertools import combinations
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / 'experiments/results'


def load(path: Path) -> dict[str, np.ndarray]:
    """Load numerical arrays without allowing pickle."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def read(path: Path) -> dict:
    """Read a JSON record."""
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def hash_manifest(root: Path) -> dict:
    manifest = read(root / 'evidence_manifest.json')
    result = {'checked': 0, 'changed_numerical_or_other': [], 'changed_plot_or_document': [], 'missing': []}
    for name, expected in manifest.items():
        path = root / name
        if not path.is_file():
            result['missing'].append(name)
            continue
        result['checked'] += 1
        if digest(path) != expected:
            key = 'changed_plot_or_document' if path.suffix.lower() in {'.png', '.pdf', '.md'} else 'changed_numerical_or_other'
            result[key].append(name)
    return result


def split_check(data: dict[str, np.ndarray]) -> dict:
    n = len(data['trajectory_id'])
    train, val = data['train_idx'], data['val_idx']
    test = data['test_idx']
    groups = [train, val, test]
    return {'sizes': [len(x) for x in groups],
            'unique_ids': len(np.unique(data['trajectory_id'])),
            'index_in_range': all(bool(np.all((x >= 0) & (x < n))) for x in groups),
            'duplicates_within': [int(len(x) - len(np.unique(x))) for x in groups],
            'pairwise_index_overlap': [int(len(np.intersect1d(a, b))) for a, b in combinations(groups, 2)],
            'covered_indices': int(len(np.unique(np.concatenate(groups))))}


def measurements(w: np.ndarray, single: bool) -> dict:
    means = w[..., :3] if single else w
    # Binomial estimates of +/-1 with 1000 shots lie on a spacing of 2/1000.
    support_error = np.abs((means + 1) * 500 - np.rint((means + 1) * 500))
    out = {'shape': list(w.shape), 'finite': bool(np.isfinite(w).all()),
           'outside_unit_interval': int(np.count_nonzero(np.abs(means) > 1 + 1e-6)),
           'off_shot_grid': int(np.count_nonzero(support_error > 1e-4)),
           'max_shot_grid_error_in_counts': float(np.max(support_error)),
           'mean_range': [float(np.min(means)), float(np.max(means))]}
    if single:
        x, y, z = (w[..., i].astype(np.float64) for i in range(3))
        out['purity_max_abs_error'] = float(np.max(np.abs(w[..., 3] - (1 + x*x + y*y + z*z)/2)))
        out['coherence_max_abs_error'] = float(np.max(np.abs(w[..., 4] - np.sqrt(x*x+y*y))))
        out['derived_purity_above_one'] = int(np.count_nonzero(w[..., 3] > 1 + 1e-6))
    return out


def counts(crossing: np.ndarray, censored: np.ndarray, time: float, caps: dict[str, float]) -> dict:
    known = ~censored.astype(bool)
    observed = crossing[known]
    return {'n': len(crossing), 'censored': int((~known).sum()),
            'early_known_le_observation': int(np.count_nonzero(known & (crossing <= time))),
            'above_train_cap_known': {k: int(np.count_nonzero(known & (crossing > v))) for k, v in caps.items()},
            'known_min': float(observed.min()) if len(observed) else None,
            'known_max': float(observed.max()) if len(observed) else None,
            'all_finite': bool(np.isfinite(crossing).all())}


def compare_fields(a: dict, b: dict, pairs: list[tuple[str, str]]) -> dict[str, bool]:
    return {f'{x}={y}': bool(x in a and y in b and np.array_equal(a[x], b[y])) for x, y in pairs}


def window_hashes(windows: np.ndarray) -> tuple[set[bytes], int]:
    """Compare float32 and float64 encodings of the stored shot values equally."""
    hashes = [hashlib.sha256(np.asarray(row, dtype='<f4').tobytes()).digest()
              for row in windows]
    return set(hashes), len(hashes) - len(set(hashes))


def frozen_split_seed(old_root: Path) -> int | None:
    """Read the constant from the frozen source, without extracting or executing it."""
    archive_path = old_root / 'source_snapshot.tar.gz'
    if not archive_path.is_file():
        return None
    with tarfile.open(archive_path, 'r:gz') as archive:
        try:
            member = archive.extractfile('scripts/kondo_initial_window.py')
        except KeyError:
            return None
        if member is None:
            return None
        tree = ast.parse(member.read().decode('utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'SPLIT_SEED'
                for target in node.targets):
            value = ast.literal_eval(node.value)
            return value if isinstance(value, int) else None
    return None


def check_nested(data: dict, design: dict, old_root: Path | None) -> tuple[dict, dict, dict]:
    """Check both the original cohort split and the extended nested split."""
    control = np.asarray(json.loads(str(data['metadata']))['control_train_indices'], dtype=int)
    indices = {'control480': control, 'large3200': data['train_idx']}
    nested = {'control_count': len(control), 'control_unique': len(np.unique(control)),
              'control_outside_large': int(len(np.setdiff1d(control, data['train_idx']))),
              'control_validation_overlap': int(len(np.intersect1d(control, data['val_idx'])))}
    if not old_root or not (old_root / 'development.npz').is_file():
        nested['old_source_unavailable'] = True
        return nested, indices, {}
    old = load(old_root / 'development.npz')
    old_n = len(old['trajectory_id'])
    order = np.random.default_rng(design['split_seed']).permutation(
        design['n_additional_development']) + old_n
    added_train = len(data['train_idx']) - len(old['train_idx'])
    nested['old_values_match'] = {key: bool(np.array_equal(data[key][:old_n], old[key]))
                                  for key in ('sequences', 't_obs', 't_decoh_abs', 'censored')}
    nested['old_control_matches'] = bool(np.array_equal(control, old['train_idx']))
    nested['split_matches_seed'] = bool(
        np.array_equal(data['train_idx'], np.concatenate((old['train_idx'], order[:added_train])))
        and np.array_equal(data['val_idx'], np.concatenate((old['val_idx'], order[added_train:]))))
    old_design = read(old_root / 'design.json')
    source_name = Path(old_design.get('source_development', '')).name
    source_file = old_root.parent / source_name / 'design.json'
    source_design = read(source_file) if source_name and source_file.is_file() else {}
    origins = source_design.get('physical_seeds', [])
    split_seed = frozen_split_seed(old_root)
    nested['old_split_seed'] = split_seed
    if split_seed is None or not origins or old_n % len(origins):
        nested['old_split_reconstruction_unavailable'] = True
    else:
        per_cohort = old_n // len(origins)
        n_train = len(old['train_idx']) // len(origins)
        train, val = [], []
        for cohort in range(len(origins)):
            rng = np.random.default_rng(np.random.SeedSequence(split_seed, spawn_key=(cohort,)))
            permutation = rng.permutation(per_cohort) + cohort * per_cohort
            train.extend(permutation[:n_train])
            val.extend(permutation[n_train:])
        nested['old_split_matches_frozen_seed'] = bool(
            np.array_equal(old['train_idx'], train) and np.array_equal(old['val_idx'], val))
    return nested, indices, source_design


def validation_checks(root: Path, suffix: str, data: dict, design: dict, single: bool) -> dict:
    """Enumerate all required validation predictions, including missing files."""
    arms = ('lstm_only', 'physics_feature', 'physics_lstm') if single else ('control480', 'large3200')
    expected = {'actual': data['t_decoh_abs'][data['val_idx']],
                'trajectory_id': data['trajectory_id'][data['val_idx']]}
    missing, mismatches = [], []
    for arm in arms:
        for seed in design['model_seeds']:
            path = root / f'validation_predictions{suffix}_{arm}_{seed}.npz'
            if not path.is_file():
                missing.append(path.name)
                continue
            prediction = load(path)
            fields = compare_fields(prediction, expected, [('actual', 'actual'), ('trajectory_id', 'trajectory_id')])
            fields['predicted_present_and_aligned'] = bool(
                'predicted' in prediction and prediction['predicted'].shape == expected['actual'].shape)
            if not all(fields.values()):
                mismatches.append(path.name)
    return {'validation_prediction_files_checked': len(arms) * len(design['model_seeds']) - len(missing),
            'validation_prediction_missing': missing,
            'validation_prediction_mismatches': mismatches}


def test_cohort(root: Path, suffix: str, seed: int, design: dict, single: bool,
                caps: dict, window_sets: dict, scenario: str) -> dict:
    """Check one saved cohort and every expected fit's prediction identity."""
    path = root / f'test_inputs{suffix}_{seed}.npz'
    if not path.is_file():
        return {'available': False, 'missing': path.name}
    test = load(path)
    hashes, duplicates = window_hashes(test['windows'])
    window_sets[f'{scenario}:test:{seed}'] = hashes
    time = 2 if single else 20
    row = {'available': True, 'measurements': measurements(test['windows'], single),
           'duplicate_window_rows': duplicates,
           'time_all_expected': bool(np.all(test['times'] == time)),
           'unique_ids': len(np.unique(test['trajectory_id'])), 'n': len(test['trajectory_id']),
           'counts': counts(test['crossing'], test['censored'], time, caps), 'predictions': {}}
    fields = ('crossing', 'censored', 'times', 'trajectory_id')
    for fit in design['model_seeds']:
        prediction = root / f'predictions{suffix}_{seed}_{fit}.npz'
        if not prediction.is_file():
            row['predictions'][str(fit)] = {'available': False, 'matches': False, 'missing': prediction.name}
            continue
        predicted = load(prediction)
        comparisons = compare_fields(predicted, test, [(key, key) for key in fields])
        arms = (('physics', 'median', 'physical_candidate_0', 'physical_candidate_1',
                 'physical_candidate_2', 'lstm_only', 'physics_feature', 'physics_lstm')
                if single else ('physics_control480', 'median_control480', 'physics_large3200',
                                'median_large3200', 'control480', 'large3200'))
        for arm in arms:
            comparisons[f'{arm}_present_and_aligned'] = bool(
                arm in predicted and predicted[arm].shape == test['crossing'].shape)
        row['predictions'][str(fit)] = {'available': True, 'matches': all(comparisons.values()),
                                        'fields': comparisons}
    return row


def run_study(root: Path, single: bool, old_root: Path | None = None) -> dict:
    """Inspect one study's saved inputs, identities, targets, and evidence."""
    design = read(root / 'design.json')
    scenarios = design['scenarios'] if single else ['kondo']
    report = {'hashes': hash_manifest(root), 'scenarios': {}, 'limitations': [
        'Per-sample time coordinates and raw shot outcomes are not stored; counts can be recovered for individual binomial means, but not the full joint outcomes. This audit does not replay acquisition.',
        'Prediction archives contain targets and IDs, not model input windows; per-fit input equality cannot be verified from prediction archives.',
        'Hashes establish agreement with the local manifest, not authenticity; checkpoints are hashed but never loaded. Replay using source snapshots and checkpoints may be feasible outside this audit.',
        'RNG stream identities derive from frozen protocol and code, not recorded RNG states; distinct seeds do not prove statistical independence.']}
    window_sets = {}
    for sid, scenario in enumerate(scenarios):
        suffix = '_' + scenario if single else ''
        data = load(root / f'development{suffix}.npz')
        hashes, duplicates = window_hashes(data['sequences'])
        window_sets[f'{scenario}:development'] = hashes
        time = 2 if single else 20
        d = {'expected_grid': {'start': 0, 'step': 0.1 if single else 1, 'points': 20,
                               'last': 1.9 if single else 19, 'recorded_per_sample_times': False},
             'split': split_check(data), 'feature_names': data['feature_names'].tolist(),
             'duplicate_window_rows': duplicates,
             'development_measurements': measurements(data['sequences'], single),
             'development_times_all_expected': bool(np.all(data['t_obs'] == time)),
             'remaining_matches': bool(np.allclose(data['remaining_time'], data['t_decoh_abs'] - data['t_obs'], rtol=0, atol=1e-5)),
             'tests': {}}
        if single:
            raw = load(root / f'development_inputs{suffix}.npz')
            pairs = [('sequences', 'windows'), ('t_decoh_abs', 'crossing'),
                     ('censored', 'censored'), ('trajectory_id', 'trajectory_id')]
            d['development_input_matches'] = compare_fields(data, raw, pairs)
            d['development_input_matches']['t_decoh_abs=crossing'] = bool(
                np.array_equal(data['t_decoh_abs'], raw['crossing'].astype(np.float32)))
            order = np.random.default_rng(design['split_seed'] + sid).permutation(len(data['trajectory_id']))
            n_train = design['n_train']
            d['split_matches_seed'] = bool(np.array_equal(data['train_idx'], order[:n_train])
                                           and np.array_equal(data['val_idx'], order[n_train:]))
            selected = {'train': read(root / f'physical_selection{suffix}.json')['selected']}
            indices = {'train': data['train_idx']}
        else:
            d['nested'], indices, _ = check_nested(data, design, old_root)
            selection = read(root / 'physical_selection.json')
            selected = {key: selection[key]['selected'] for key in indices}
        caps = {key: float(data['t_decoh_abs'][idx].max()) for key, idx in indices.items()}
        d['train_caps'] = {key: {'computed': value, 'recorded': selected[key]['cap'],
                                 'matches': bool(np.isclose(value, selected[key]['cap'], rtol=0, atol=1e-6))}
                           for key, value in caps.items()}
        d['development_counts'] = counts(data['t_decoh_abs'], data['censored'], time, caps)
        d['development_counts_by_split'] = {
            key: counts(data['t_decoh_abs'][idx], data['censored'][idx], time, caps)
            for key, idx in {'train': data['train_idx'], 'validation': data['val_idx']}.items()}
        d.update(validation_checks(root, suffix, data, design, single))
        for seed in design['test_seeds']:
            d['tests'][str(seed)] = test_cohort(root, suffix, seed, design, single, caps, window_sets, scenario)
        report['scenarios'][scenario] = d
    report['identical_window_rows_across_cohorts'] = {
        f'{a} / {b}': len(window_sets[a] & window_sets[b])
        for a, b in combinations(window_sets, 2) if window_sets[a] & window_sets[b]}
    if single:
        # The physical child is compressed to 32 bits before seeding the runner.
        physical = {}
        for origin, n in [(design['development_seed'], design['n_development'])] + [(s, design['n_test']) for s in design['test_seeds']]:
            for scenario_index in range(len(scenarios)):
                for index in range(n):
                    value = int(np.random.SeedSequence(origin, spawn_key=(scenario_index, index, 0)).generate_state(1)[0])
                    physical.setdefault(value, []).append([origin, scenarios[scenario_index], index])
        collisions = [v for v in physical.values() if len(v) > 1]
        report['rng_identity'] = {'development_seed': design['development_seed'], 'test_seeds': design['test_seeds'],
            'identity': '(cohort seed, scenario index, trajectory index, stream 0 physical or 1 shots)',
            'same_numeric_ids_across_scenarios_or_cohorts_are_not_global_id_collisions': True,
            'split_seeds': [design['split_seed'] + i for i in range(len(scenarios))],
            'physical_32bit_seed_collisions': collisions,
            'configuration_stream': 'build_configs restarts the same cohort-seeded RNG per scenario, consuming sequential scenario-specific sections; this is a shared stream, not independent scenario seeds.'}
    else:
        old_design = read(old_root / 'design.json') if old_root and (old_root / 'design.json').exists() else {}
        source_name = Path(old_design.get('source_development', '')).name
        source_design_path = old_root.parent / source_name / 'design.json' if old_root and source_name else Path('/nonexistent')
        source_design = read(source_design_path) if source_design_path.is_file() else {}
        old_origins = source_design.get('physical_seeds', [])
        origins = old_origins + [design['development_seed']] + design['test_seeds']
        report['rng_identity'] = {'old_development_origins': old_origins, 'old_origins_available': bool(old_origins), 'additional_development_origin': design['development_seed'], 'test_origins': design['test_seeds'],
            'reused_origin_seeds': sorted({x for x in origins if origins.count(x)>1}), 'identity': '(origin seed, trajectory index); stored development IDs are renumbered across origins',
            'old_origin_mapping': 'first 600 rows: three consecutive cohorts of 200 in the source schedule design seed order'}
    return report


def audit(results=RESULTS):
    return {'single_qubit': run_study(results/'single_qubit_initial_window_20261213', True),
            'kondo': run_study(results/'kondo_initial_size_20261213', False, results/'kondo_initial_window_20261213')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=RESULTS)
    parser.add_argument('--output', type=Path, help='JSON output path (outside experiments/results)')
    args = parser.parse_args()
    if args.output and (args.output.resolve().is_relative_to(args.results_root.resolve()) or args.output.resolve().is_relative_to(RESULTS.resolve())):
        parser.error('output must be outside results root')
    try:
        result = json.dumps(audit(args.results_root), indent=2, allow_nan=False) + '\n'
    except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
        parser.exit(2, f'audit failed: {exc}\n')
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end='')


if __name__ == '__main__':
    main()
