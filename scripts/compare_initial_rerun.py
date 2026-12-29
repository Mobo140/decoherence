"""Read-only Q1/Q2 rerun comparison and optional isolated origin regeneration.

NPZ arrays are loaded with pickle disabled and compared by member names,
dtypes, shapes and exact values. Computation durations in validation rows are
the sole JSON exception. Output contains logical names, never absolute paths.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from scripts.compare_dimer_rerun import json_differences, overlaps

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/'experiments/results'
NAMES = {'q1': 'single_qubit_initial_window_20261213', 'q2': 'kondo_initial_size_20261213'}
ORIGIN = REFERENCE/'kondo_initial_window_20261213'
SCHEDULE = REFERENCE/'kondo_schedule_check_20261213'
ORIGIN_SEEDS = (20261330, 20261331, 20261332)
FIELDS = {'windows', 'times', 'crossing', 'censored', 'trajectory_id', 'end'}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_npz(path):
    """Materialize safe, uniquely named NPZ members without object pickles."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if (len(names) != len(set(names)) or any(not n.endswith('.npy') or '/' in n or '\\' in n for n in names)):
            raise ValueError('invalid NPZ members')
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {n[:-4] for n in names}:
            raise ValueError('inconsistent NPZ members')
        return {key: archive[key] for key in archive.files}


def compare_arrays(left, right):
    differences = []
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            differences.append({'array': key, 'issue': 'missing member'})
            continue
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if a.shape != b.shape or a.dtype != b.dtype:
            differences.append({'array': key, 'issue': 'shape or dtype',
                                'reference_shape': list(a.shape), 'rerun_shape': list(b.shape),
                                'reference_dtype': str(a.dtype), 'rerun_dtype': str(b.dtype)})
            continue
        equal = np.array_equal(a, b, equal_nan=True) if a.dtype.kind in 'fc' else np.array_equal(a, b)
        if not equal:
            differences.append({'array': key, 'issue': 'values'})
    return differences


def load_chunks(folder, seed, n=200, *, reference_folder=None):
    """Read and authenticate exactly 20 ten-row shards; do not write an NPZ."""
    expected = {f'{i:04d}.{ext}' for i in range(0, n, 10) for ext in ('npz', 'json')}
    if not folder.is_dir() or {p.name for p in folder.iterdir() if p.is_file()} != expected:
        raise ValueError(f'cohort {seed}: missing or extra chunk files')
    parts = []
    for first in range(0, n, 10):
        stem = f'{first:04d}'
        path = folder/f'{stem}.npz'
        if reference_folder is not None:
            old = reference_folder/f'{stem}.npz'
            if old.is_file() and path.samefile(old):
                raise ValueError(f'cohort {seed}: reference and rerun share a chunk')
        meta = json.loads((folder/f'{stem}.json').read_text())
        if (meta.get('sha256') != _sha(path) or meta.get('seed') != seed
                or meta.get('first') != first or meta.get('n') != 10):
            raise ValueError(f'cohort {seed}: invalid chunk {stem}')
        part = load_npz(path)
        if set(part) != FIELDS or any(len(v) != 10 for v in part.values()):
            raise ValueError(f'cohort {seed}: invalid fields in chunk {stem}')
        parts.append(part)
    merged = {key: np.concatenate([p[key] for p in parts]) for key in sorted(FIELDS)}
    if not np.array_equal(merged['trajectory_id'], np.arange(n)) or not np.all(merged['times'] == 20.):
        raise ValueError(f'cohort {seed}: invalid identities or observation times')
    return merged


def expected_files(study):
    if study == 'q1':
        scenarios, fits, cohorts = 'ABC', (20261380, 20261381, 20261382), (20261390, 20261391, 20261392)
        arms = ('lstm_only', 'physics_feature', 'physics_lstm')
        npz = {f'development_{a}.npz' for a in scenarios} | {f'development_inputs_{a}.npz' for a in scenarios}
        npz |= {f'validation_predictions_{a}_{m}_{s}.npz' for a in scenarios for m in arms for s in fits}
        npz |= {f'test_inputs_{a}_{c}.npz' for a in scenarios for c in cohorts}
        npz |= {f'predictions_{a}_{c}_{s}.npz' for a in scenarios for c in cohorts for s in fits}
        js = {'results.json'} | {f'physical_selection_{a}.json' for a in scenarios}
        js |= {f'validation_{a}_{s}.json' for a in scenarios for s in fits}
        assert len(npz) == 69 and len(js) == 13
    elif study == 'q2':
        fits, cohorts = (20261350, 20261351, 20261352), (20261360, 20261361, 20261362)
        npz = {'development.npz'} | {f'test_inputs_{c}.npz' for c in cohorts}
        npz |= {f'validation_predictions_{a}_{s}.npz' for a in ('control480', 'large3200') for s in fits}
        npz |= {f'predictions_{c}_{s}.npz' for c in cohorts for s in fits}
        js = {'results.json', 'physical_selection.json'}
        js |= {f'validation_{s}.json' for s in fits}
        assert len(npz) == 19 and len(js) == 5
    else:
        raise ValueError('unknown study')
    return npz, js


def _json_value(path):
    return json.loads(path.read_text(), parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def _validation_exceptions(name, a, b):
    if not name.startswith('validation_') or not isinstance(a, dict) or not isinstance(b, dict):
        return set()
    return {('rows', i, 'seconds') for i in range(max(len(a.get('rows', [])), len(b.get('rows', []))))}


def _check_json_counts(study, name, data):
    if name == 'results.json':
        expected = (216, 135, 9) if study == 'q1' else (54, 27, 6)
        if not isinstance(data, dict):
            raise ValueError('results must be a JSON object')
        for field, n in zip(('summaries', 'contrasts', 'coverage'), expected):
            values = data.get(field)
            if not isinstance(values, list):
                raise ValueError(f'results field {field} must be a list of {n} rows')
            if len(values) != n:
                raise ValueError(f'results field {field} must have {n} rows, found {len(values)}')
    elif name.startswith('physical_selection'):
        if not isinstance(data, dict):
            raise ValueError('physical selection must be a JSON object')
        selections = [('single', data)] if study == 'q1' else [(k, data.get(k)) for k in ('control480', 'large3200')]
        n = 3 if study == 'q1' else 2
        for arm, entry in selections:
            if not isinstance(entry, dict) or not isinstance(entry.get('candidates'), list):
                raise ValueError(f'physical selection {arm} must contain a candidate list')
            if len(entry['candidates']) != n or 'selected' not in entry:
                raise ValueError(f'physical selection {arm} must contain {n} candidates and a selected entry')
    elif name.startswith('validation_'):
        n = 3 if study == 'q1' else 2
        if not isinstance(data, dict) or not isinstance(data.get('rows'), list):
            raise ValueError(f'validation must contain a list of {n} fit rows')
        if len(data['rows']) != n:
            raise ValueError(f'validation must contain {n} fit rows, found {len(data["rows"])}')


def _check_array_counts(study, name, arrays):
    if name.startswith('development_inputs_'):
        required = {'windows': 1000, 'times': 1000, 'crossing': 1000, 'censored': 1000, 'trajectory_id': 1000}
    elif name.startswith('development'):
        n, train, val = (1000, 800, 200) if study == 'q1' else (3600, 3200, 400)
        required = {'sequences': n, 't_obs': n, 't_decoh_abs': n, 'censored': n,
                    'trajectory_id': n, 'train_idx': train, 'val_idx': val, 'test_idx': 0}
    elif name.startswith('validation_predictions_'):
        n = 200 if study == 'q1' else 400
        required = {'predicted': n, 'actual': n, 'trajectory_id': n}
    else:
        required = {'times': 200, 'crossing': 200, 'censored': 200, 'trajectory_id': 200}
        if name.startswith('test_inputs_'):
            required['windows'] = 200
    for key, n in required.items():
        if key not in arrays:
            raise ValueError(f'archive missing required member {key}')
        if arrays[key].ndim == 0:
            raise ValueError(f'archive member {key} must have {n} rows, found scalar')
        if len(arrays[key]) != n:
            raise ValueError(f'archive member {key} must have {n} rows, found {len(arrays[key])}')


def compare_study(reference, rerun, study):
    reference, rerun = Path(reference), Path(rerun)
    expected_npz, expected_json = expected_files(study)
    if not reference.is_dir() or not rerun.is_dir():
        raise ValueError(f'{study}: reference or rerun directory is missing')
    if overlaps(reference, rerun):
        raise ValueError(f'{study}: reference and rerun directories overlap')
    excluded = {'validation_replay.json', 'test_replay.json'} if study == 'q2' else set()
    relevant = lambda p: {x.name for x in p.iterdir() if x.is_file() and x.name not in excluded and
                          (x.suffix == '.npz' or x.name == 'results.json' or
                           x.name.startswith(('physical_selection', 'validation_')) and x.suffix == '.json')}
    expected = expected_npz | expected_json
    reference_files, rerun_files = relevant(reference), relevant(rerun)
    if not reference_files:
        raise ValueError(f'{study}: reference contains no scientific files')
    missing_ref = sorted(expected-reference_files)
    optional_q2 = {f'test_inputs_{s}.npz' for s in (20261360, 20261361, 20261362)} if study == 'q2' else set()
    missing = sorted(expected-rerun_files-optional_q2)
    extra_ref, extra = sorted(reference_files-expected), sorted(rerun_files-expected)
    report = {'status': 'match', 'expected_npz': len(expected_npz), 'expected_json': len(expected_json),
              'missing_reference': missing_ref, 'missing_rerun': missing,
              'extra_reference': extra_ref, 'extra_rerun': extra, 'files': {}}
    if excluded:
        report['excluded_independent_prediction_replays'] = sorted(excluded)
    if any((missing_ref, missing, extra_ref, extra)):
        report['status'] = 'different'
    for name in sorted(expected & reference_files):
        other = rerun/name
        if not other.is_file() and name not in optional_q2:
            continue
        try:
            if other.is_file() and (reference/name).samefile(other):
                raise ValueError('reference and rerun share a file')
            if name.endswith('.npz'):
                left = load_npz(reference/name)
                if other.is_file():
                    right = load_npz(other)
                    source = 'archive'
                else:
                    seed = int(name.removeprefix('test_inputs_').removesuffix('.npz'))
                    right = load_chunks(rerun/'test_chunks'/str(seed), seed,
                                        reference_folder=reference/'test_chunks'/str(seed))
                    source = 'verified chunks'
                _check_array_counts(study, name, left)
                _check_array_counts(study, name, right)
                diffs = compare_arrays(left, right)
                report['files'][name] = {'arrays': len(left), 'source': source, 'differences': diffs}
            else:
                left, right = _json_value(reference/name), _json_value(other)
                _check_json_counts(study, name, left)
                _check_json_counts(study, name, right)
                diff, timings = json_differences(left, right, _validation_exceptions(name, left, right))
                diffs = diff
                report['files'][name] = {'differences': diff, 'duration_differences': timings}
            if diffs:
                report['status'] = 'different'
        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, EOFError) as exc:
            message = re.sub(r'(?<!\w)/(?:[^\s,:;]+)', '<path>', str(exc))
            report['files'][name] = {'error': f'{type(exc).__name__}: {message}'}
            report['status'] = 'different'
    return report


def compare(rerun, studies=('q1', 'q2')):
    rerun = Path(rerun)
    if not rerun.is_dir() or overlaps(rerun, REFERENCE):
        raise ValueError('rerun must be an existing directory outside the reference tree')
    if len(set(studies)) != len(studies) or not studies or any(s not in NAMES for s in studies):
        raise ValueError('select q1 and/or q2')
    results = {s: compare_study(REFERENCE/NAMES[s], rerun/s, s) for s in studies}
    return {'status': 'match' if all(r['status'] == 'match' for r in results.values()) else 'different',
            'comparison': 'exact array values, shapes and dtypes; exact JSON except validation computation seconds',
            'studies': results}


def _origin_plan():
    """Check the frozen 600-row source design and identical original recipe."""
    schedule = _json_value(SCHEDULE/'design.json')
    initial = _json_value(ORIGIN/'design.json')
    if (schedule.get('physical_seeds') != list(ORIGIN_SEEDS)
            or schedule.get('n_trajectories') != 200
            or schedule.get('schedule') != {'times': [20., 40., 80., 160., 320., 640.], 'window_length': 20}
            or initial.get('n_train') != 480 or initial.get('n_validation') != 120
            or initial.get('source_development') != 'experiments/results/kondo_schedule_check_20261213'):
        raise ValueError('origin design or 600-row split differs from the frozen protocol')
    recipe = SCHEDULE/'recipe.json'
    expected = schedule.get('implementation_sha256', {}).get('experiments/results/kondo_schedule_check_20261213/recipe.json')
    initial_expected = initial.get('implementation_sha256', {}).get('experiments/results/kondo_initial_window_20261213/recipe.json')
    if not expected or _sha(recipe) != expected or _sha(ORIGIN/'recipe.json') != initial_expected or expected != initial_expected:
        raise ValueError('origin recipe differs from the frozen design')
    original_expected = initial.get('implementation_sha256', {}).get('experiments/results/kondo_initial_window_20261213/development.npz')
    if not original_expected or _sha(ORIGIN/'development.npz') != original_expected:
        raise ValueError('origin 600-row development archive differs from the frozen design')
    return schedule


def reconstruct_origin(chunks):
    """Independently reconstruct the 600-row dataset and frozen split."""
    from src.data.dataset import Dataset
    from src.data.kondo_physics_features import PAULI_NAMES

    if set(chunks) != set(ORIGIN_SEEDS):
        raise ValueError('origin cohorts do not match the three frozen seeds')
    train, val = [], []
    for cohort, seed in enumerate(ORIGIN_SEEDS):
        part = chunks[seed]
        if set(part) != FIELDS or any(len(part[key]) != 200 for key in FIELDS):
            raise ValueError(f'cohort {seed}: invalid origin fields or row count')
        if not np.array_equal(part['trajectory_id'], np.arange(200)) or not np.all(part['times'] == 20.):
            raise ValueError(f'cohort {seed}: invalid origin identities or observation times')
        order = np.random.default_rng(np.random.SeedSequence(20261339, spawn_key=(cohort,))).permutation(200)
        train.extend((200*cohort+order[:160]).tolist())
        val.extend((200*cohort+order[160:]).tolist())
    absolute = np.concatenate([chunks[seed]['crossing'] for seed in ORIGIN_SEEDS]).astype(np.float32)
    times = np.concatenate([chunks[seed]['times'] for seed in ORIGIN_SEEDS]).astype(np.float32)
    return Dataset(
        sequences=np.concatenate([chunks[seed]['windows'] for seed in ORIGIN_SEEDS]).astype(np.float32),
        t_obs=times, t_decoh_abs=absolute, remaining_time=absolute-times,
        risk_labels=(absolute-times <= 1.).astype(np.float32),
        train_idx=np.asarray(train), val_idx=np.asarray(val), test_idx=np.array([], dtype=int),
        feature_names=list(PAULI_NAMES), metadata={'dt': 1., 'fixed_initial_window': True},
        context={}, censored=np.concatenate([chunks[seed]['censored'] for seed in ORIGIN_SEEDS]),
        trajectory_id=np.arange(len(times)))


def regenerate_origin(destination, output=None):
    """Regenerate only 3x200 prefix windows in a new isolated directory.

    Independently reconstruct the splits and derived fields from regenerated
    windows. No frozen paths are modified and mismatches never trigger resampling.
    """
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('origin output directory already exists')
    if destination.resolve().is_relative_to(ROOT.resolve()) or overlaps(destination, REFERENCE):
        raise ValueError('origin output directory must be outside the project')
    output = Path(output) if output is not None else destination/'comparison.json'
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('origin report must be new and outside the project')
    if output.resolve().is_relative_to(destination.resolve()) and output.parent.resolve() != destination.resolve():
        raise ValueError('origin report inside output directory must be a direct child')
    _origin_plan()
    from scripts import kondo_initial_size as size
    from scripts import kondo_initial_window as initial
    from src.data.archives import load_dataset
    if initial.SPLIT_SEED != 20261339 or tuple(initial.SCHEDULE.times) != (20.,) or initial.SCHEDULE.window_length != 20:
        raise ValueError('origin prefix or split implementation differs from the frozen protocol')
    destination.mkdir(parents=False, exist_ok=False)
    chunks = {}
    for seed in ORIGIN_SEEDS:
        folder = destination/'chunks'/str(seed)
        size._generate(SCHEDULE, folder, 200, seed, 0, 200)
        chunks[seed] = load_chunks(folder, seed)
    actual = reconstruct_origin(chunks)
    expected = load_dataset(ORIGIN/'development.npz')
    comparisons = {}
    for field in dataclasses.fields(expected):
        a, b = getattr(expected, field.name), getattr(actual, field.name)
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
            differences = compare_arrays({field.name: a}, {field.name: b})
        else:
            differences, _ = json_differences(a, b)
        comparisons[field.name] = differences
    report = {'status': 'match' if all(not x for x in comparisons.values()) else 'different',
              'cohorts': len(ORIGIN_SEEDS), 'rows': 600, 'per_cohort': 200,
              'comparison': 'independently reconstructed dataset fields, including split indices and provenance',
              'fields': comparisons}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--rerun', type=Path)
    mode.add_argument('--regenerate-origin', type=Path, metavar='NEW_DIR')
    parser.add_argument('--study', default='all', help='q1, q2, q1,q2, or all')
    parser.add_argument('--output', type=Path, help='new report file; required for --rerun')
    args = parser.parse_args()
    try:
        if args.regenerate_origin is not None:
            if args.study != 'all':
                raise ValueError('--study applies only to --rerun')
            report = regenerate_origin(args.regenerate_origin, args.output)
        else:
            if args.output is None:
                raise ValueError('--output is required for --rerun')
            output = args.output
            if output.exists() or output.is_symlink():
                raise ValueError('report file already exists')
            if output.resolve().is_relative_to(ROOT.resolve()) or output.resolve().is_relative_to(args.rerun.resolve()):
                raise ValueError('report file must be outside the project and rerun directories')
            studies = ('q1', 'q2') if args.study == 'all' else tuple(args.study.split(','))
            report = compare(args.rerun, studies)
            with output.open('x') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write('\n')
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as exc:
        message = re.sub(r'(?<!\w)/(?:[^\s,:;]+)', '<path>', str(exc))
        parser.exit(2, f'comparison failed: {type(exc).__name__}: {message}\n')
    if report['status'] != 'match':
        parser.exit(1, 'differences or missing files; see report\n')


if __name__ == '__main__':
    main()
