#!/usr/bin/env python3
"""Repeat K1/K2/K3 with isolated sources and preserved drivers.

Uses the historical source snapshot when present and the current source tree
otherwise. The report identifies the chosen source and records its hashes.
Each child runs with ``-I -B`` and an explicitly selected package.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def select_snapshot(root):
    """Choose the archived source when available, otherwise the checkout."""
    root = Path(root)
    archived = root/'experiments/results/kondo_physics_comparison_20261213/source_snapshot'
    if (archived/'src'/'__init__.py').is_file():
        return archived
    if not (root/'src'/'__init__.py').is_file():
        raise FileNotFoundError("Neither the historical snapshot nor the current source is available")
    return root


SNAPSHOT = select_snapshot(ROOT)
SOURCES = ROOT/'notes/research_20261215/bath_sources'
REFERENCES = {'K1': ROOT/'notes/research_20261215/kondo_modulation_sweep.csv',
              'K2': ROOT/'notes/research_20261215/kondo_reactive_sweep.csv',
              'K3': ROOT/'notes/research_20261215/kondo_redfield_compare.csv',
              'K3_archive': SOURCES/'k3_archive.csv'}
DRIVERS = {'K1': SOURCES/'k1_driver.py', 'K2': SOURCES/'k2_driver.py',
           'K3': SOURCES/'k3_driver.py'}
EXPECTED_ROWS = {'K1': 216, 'K2': 216, 'K3': 54}
_BOOTSTRAP = '''import pathlib, runpy, sys
snapshot = pathlib.Path(sys.argv[1]).resolve()
driver = pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(snapshot))
import src
if not pathlib.Path(src.__file__).resolve().is_relative_to(snapshot):
    raise RuntimeError("src was not loaded from the chosen snapshot")
sys.argv = sys.argv[2:]
runpy.run_path(str(driver), run_name="__main__")
'''


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(kind, output):
    """Use isolated Python and immutable drivers with their fixed sweep design."""
    args = {'K1': ['--points', '9', '--seeds', '11,23,37', '--t-max', '800', '--dt', '1'],
            'K2': ['--points', '9', '--seeds', '11,23,37', '--bandwidths', '10,30,100'],
            'K3': ['--points', '9', '--seeds', '11,23,37', '--t-max', '200', '--dt', '1']}[kind]
    return [sys.executable, '-I', '-B', '-c', _BOOTSTRAP, str(SNAPSHOT), str(DRIVERS[kind]),
            *args, '--out', str(output)]


def read_table(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'empty table: {path}')
    return rows


def key(row, kind):
    base = (row['interaction'], float(row['kF_d']), int(row['seed']))
    if kind == 'K1':
        return base+(row['profile'],)
    if kind == 'K2':
        return base+(row['model'], row['bandwidth'])
    return base+(float(row['t_max']),)


NUMERIC_FIELDS = frozenset({
    'kF_d', 'seed', 'bandwidth', 't_max', 'T2E', 'delta_T2E', 'gamma_max',
    'rho_j_effective', 'max_decoherence_rate', 'min_nonzero_gap', 'secular_ratio',
    'thermal_ratio', 'max_state_distance', 'final_state_distance', 'max_trace_error',
    'max_hermiticity_error', 'min_redfield_eigenvalue',
})


def validate_numeric_fields(row):
    """Reject nonfinite numbers even if the same token appears in both files."""
    for name in NUMERIC_FIELDS.intersection(row):
        value = row[name].strip()
        if not value:
            if name == 'bandwidth' and row.get('model') == 'dissipative':
                continue
            if name in ('T2E', 'delta_T2E') and row.get('censored') == 'True':
                continue
            raise ValueError(f'unexpected empty numeric field: {name}')
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f'invalid numeric field: {name}') from None
        if not math.isfinite(number):
            raise ValueError(f'nonfinite numeric field: {name}')


def compare(repeated, reference, kind):
    """Compare all fields in matched rows; differences are absolute values."""
    actual_rows, expected_rows = read_table(repeated), read_table(reference)
    if len(actual_rows) != EXPECTED_ROWS[kind] or len(expected_rows) != EXPECTED_ROWS[kind]:
        raise ValueError(f'{kind}: unexpected row count')
    for row in actual_rows + expected_rows:
        validate_numeric_fields(row)
    actual = {key(row, kind): row for row in actual_rows}
    expected = {key(row, kind): row for row in expected_rows}
    if len(actual) != len(actual_rows) or len(expected) != len(expected_rows) or set(actual) != set(expected):
        raise ValueError(f'{kind}: duplicate or mismatched paired keys')
    fields = set(actual_rows[0])
    if fields != set(expected_rows[0]):
        raise ValueError(f'{kind}: different columns')
    statistics = {field: {'max_absolute_difference': 0., 'different_rows': 0} for field in sorted(fields)}
    for identity, row in actual.items():
        other = expected[identity]
        if set(row) != fields or set(other) != fields:
            raise ValueError(f'{kind}: inconsistent row columns')
        for field in fields:
            a, b = row[field], other[field]
            if a == b:
                continue
            statistics[field]['different_rows'] += 1
            try:
                a_num, b_num = float(a), float(b)
            except ValueError:
                raise ValueError(f'{kind}: categorical mismatch for {identity}, {field}') from None
            if not math.isfinite(a_num) or not math.isfinite(b_num):
                raise ValueError(f'{kind}: nonfinite numeric value')
            statistics[field]['max_absolute_difference'] = max(
                statistics[field]['max_absolute_difference'], abs(a_num-b_num))
    return {'rows': len(actual), 'matched_keys': True, 'fields': statistics}


def execute(kind, output):
    result = subprocess.run(command(kind, output), cwd=SNAPSHOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f'{kind} subprocess failed ({result.returncode}): {result.stderr[-3000:]}')
    return {'stdout': result.stdout, 'stderr': result.stderr}


def run(out):
    out = Path(out).resolve()
    target = out
    if target.is_relative_to((ROOT/'experiments/results').resolve()) or target.is_relative_to((ROOT/'notes').resolve()):
        raise ValueError('output must be outside saved results and notes')
    # All drivers only receive freshly created file paths.
    out.mkdir(parents=True, exist_ok=False)
    destinations = {kind: out/f'{kind.lower()}.csv' for kind in DRIVERS}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {kind: pool.submit(execute, kind, destinations[kind]) for kind in DRIVERS}
        logs = {kind: futures[kind].result() for kind in DRIVERS}
    comparisons = {kind: compare(destinations[kind], REFERENCES[kind], kind) for kind in DRIVERS}
    comparisons['K3_archive'] = compare(destinations['K3'], REFERENCES['K3_archive'], 'K3')
    snapshot_files = sorted((SNAPSHOT/'src').rglob('*.py'))
    source_hashes = {str(path.relative_to(ROOT)): digest(path) for path in snapshot_files}
    source_hashes.update({str(path.relative_to(ROOT)): digest(path) for path in DRIVERS.values()})
    source_hashes[str((SOURCES/'k3_archive.csv').relative_to(ROOT))] = digest(SOURCES/'k3_archive.csv')
    versions = {name: metadata.version(name) for name in ('numpy', 'scipy', 'qutip')}
    report = {'snapshot': str(SNAPSHOT.relative_to(ROOT)),
              'source_kind': 'current' if SNAPSHOT == ROOT else 'historical_snapshot',
              'source_sha256': source_hashes,
              'reference_sha256': {name: digest(path) for name, path in REFERENCES.items()},
              'output_sha256': {kind: digest(path) for kind, path in destinations.items()},
              'environment': {'python': sys.version, **versions}, 'comparison': comparisons,
              'isolation': 'Each child uses -I -B; the selected source is first on sys.path and src origin is checked.',
              'commands': {kind: command(kind, destinations[kind]) for kind in DRIVERS},
              'notes': 'K3 distances are absolute Qobj operator trace norms; no division by two or T2.',
              'logs': logs}
    (out/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.out)


if __name__ == '__main__':
    main()
