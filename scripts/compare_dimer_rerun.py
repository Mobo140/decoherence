"""Compare frozen results and reruns without pickle or modifying inputs.

``status`` compares bytes and metadata strictly; ``scientific_status`` allows
only authenticated operational differences, and ``integrity_status`` reports
whether the relevant archive links could be verified. The default exit code
uses strict status; ``--scientific`` selects the scientific status.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'experiments/results/dimer_readout_20261215'
STUDIES = ('calibrated', 'probe', 'window', 'adaptive', 'assumptions',
           'calibration_inputs', 'calibration_training', 'calibration',
           'preparation_final', 'preparation_readout_final')
# Only durations of computations, not physical times or labels.
TIMINGS = {
    'window': {'fit_seconds'},
    'assumptions': {'fit_seconds'},
    'calibration_inputs': {'runtime_seconds'},
    'calibration_training': {'runtime_seconds'},
    'preparation_final': {'fit_seconds', 'prep_seconds'},
}
# Only known operational metadata in their original files is exempt. All
# source, model and archive digests remain strict, even when timing explains one.
JSON_EXCEPTIONS = {
    ('probe', 'config.json'): {('elapsed_seconds',)},
    ('window', 'manifest.json'): {('evidence_verification', 'non_inference_source_mismatches')},
    ('assumptions', 'manifest.json'): {
        ('evidence_verification', 'non_inference_source_mismatches')},
    ('calibration_inputs', 'manifest.json'): {
        ('evidence_verification', 'non_inference_source_mismatches'),
        ('reused_from',), ('reused_rows',), ('runtime_seconds_total',),
        ('runtime_seconds_per_row_median',),
    },
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archive_arrays(path: Path) -> dict:
    """Hash each uncompressed .npy including header and NaN bit patterns."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if (not names or len(set(names)) != len(names)
                or any(not n.endswith('.npy') or '/' in n for n in names)):
            raise ValueError('invalid or duplicate NPZ members')
        hashes = {n[:-4]: digest(archive.read(n)) for n in names}
    result = {}
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(hashes):
            raise ValueError('inconsistent NPZ member names')
        for name in data.files:
            array = data[name]  # materialize every member; rejects object arrays
            dtype = array.dtype.descr if array.dtype.fields else array.dtype.str
            result[name] = {'shape': list(array.shape), 'dtype': dtype,
                            'sha256': hashes[name]}
    if not any(np.prod(item['shape'], dtype=np.int64) for item in result.values()):
        raise ValueError('NPZ contains no data')
    return result


def compare_npz(reference: Path, rerun: Path, study: str) -> dict:
    if reference.samefile(rerun):
        raise ValueError('reference and rerun share a file')
    left, right = archive_arrays(reference), archive_arrays(rerun)
    differences, timings = [], []
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            differences.append({'array': key, 'issue': 'missing array'})
            continue
        a, b = left[key], right[key]
        if a['shape'] != b['shape'] or a['dtype'] != b['dtype']:
            differences.append({'array': key, 'issue': 'shape or dtype',
                                'reference': {k: a[k] for k in ('shape', 'dtype')},
                                'rerun': {k: b[k] for k in ('shape', 'dtype')}})
        elif a['sha256'] != b['sha256']:
            item = {'array': key, 'issue': 'content', 'reference_sha256': a['sha256'],
                    'rerun_sha256': b['sha256']}
            (timings if key in TIMINGS.get(study, set()) else differences).append(item)
    return {'arrays': len(left), 'differences': differences, 'timing_differences': timings}


def json_differences(a, b, exceptions=frozenset(), keys=(), metadata=False):
    """Compare JSON exactly, with explicit file-specific operational exceptions."""
    scientific, meta = [], []
    path = ''.join('/' + ('<absolute-path>' if Path(str(k)).is_absolute() else str(k))
                   for k in keys)
    metadata = metadata or keys in exceptions
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            child = keys + (key,)
            tagged = metadata or child in exceptions
            safe_key = '<absolute-path>' if Path(key).is_absolute() else key
            if key not in a or key not in b:
                (meta if tagged else scientific).append(f'{path}/{safe_key}: missing')
            else:
                x, y = json_differences(a[key], b[key], exceptions, child, tagged)
                scientific.extend(x)
                meta.extend(y)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            (meta if metadata else scientific).append(path + ': length')
        for i, (x, y) in enumerate(zip(a, b)):
            xdiff, ydiff = json_differences(x, y, exceptions, keys + (i,), metadata)
            scientific.extend(xdiff)
            meta.extend(ydiff)
    elif type(a) is not type(b) or json.dumps(a, allow_nan=False) != json.dumps(b, allow_nan=False):
        (meta if metadata else scientific).append(path + ': value')
    return scientific, meta


def compare_study(reference: Path, rerun: Path, study: str) -> dict:
    a, b = reference / study, rerun / study
    result = {'status': 'match', 'files': {}, 'missing': [], 'extra': []}
    if not a.is_dir() or not b.is_dir():
        missing = 'reference study' if not a.is_dir() else 'rerun study'
        result.update(status='unavailable', missing=[missing])
        return result
    files_a = {str(p.relative_to(a)) for p in a.rglob('*')
               if p.is_file() and p.suffix in {'.npz', '.json'}}
    files_b = {str(p.relative_to(b)) for p in b.rglob('*')
               if p.is_file() and p.suffix in {'.npz', '.json'}}
    result['missing'], result['extra'] = sorted(files_a - files_b), sorted(files_b - files_a)
    if result['missing'] or result['extra'] or not files_a:
        result['status'] = 'different'
        if not files_a:
            result['missing'].append('no files to compare')
    for name in sorted(files_a & files_b):
        try:
            if name.endswith('.npz'):
                record = compare_npz(a / name, b / name, study)
                bad = bool(record['differences'] or record['timing_differences'])
            else:
                with (a / name).open() as f:
                    left = json.load(f)
                with (b / name).open() as f:
                    right = json.load(f)
                if not isinstance(left, dict) or not isinstance(right, dict):
                    raise ValueError('JSON document must be an object')
                scientific, metadata = json_differences(
                    left, right, JSON_EXCEPTIONS.get((study, name), frozenset()))
                digests = [item for item in scientific if 'sha256' in item.lower()]
                scientific = [item for item in scientific if item not in digests]
                record = {'differences': scientific, 'digest_differences': digests,
                          'metadata_differences': metadata}
                bad = bool(scientific or digests or metadata)
            if bad:
                result['status'] = 'different'
            result['files'][name] = record
        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, EOFError) as error:
            result['status'] = 'different'
            result['files'][name] = {'error': type(error).__name__}
    return result


def overlaps(a: Path, b: Path) -> bool:
    """Resolve symlinks before testing equality and containment."""
    a, b = a.resolve(), b.resolve()
    return a.is_relative_to(b) or b.is_relative_to(a)


def validate_inputs(reference: Path, rerun: Path, studies: list[str],
                    output: Path | None = None) -> None:
    if not studies or any(name not in STUDIES for name in studies):
        raise ValueError('select at least one valid study')
    if overlaps(reference, rerun):
        raise ValueError('reference and rerun must be distinct, non-nested directories')
    if output is not None and (output.resolve().is_relative_to(reference.resolve())
                               or output.resolve().is_relative_to(rerun.resolve())):
        raise ValueError('output must be outside reference and rerun')
    for study in studies:
        a, b = reference / study, rerun / study
        if overlaps(a, b):
            raise ValueError(f'{study}: study directories overlap')
        if not a.is_dir() or not b.is_dir():
            continue
        for left in a.rglob('*'):
            right = b / left.relative_to(a)
            if left.is_file() and right.is_file() and left.samefile(right):
                raise ValueError(f'{study}: reference and rerun share a file')


BATH_HASHES = frozenset({
    '2292f15ab7c8355bccfa7a025de1c1afa9c49035db4b886002c98250e1ac6a18',
    'af8d7859537a6e110b3075f6f0a1a1e6172f0cc019fb64355046862cdf785281',
})
BATH_RATE_HASH = '80e16a31f547a7469adbeae8932dacc0b77e4dc5bd1b1a7b197d234f0bb4ac35'


def bath_proof() -> bool:
    """Authenticate both named versions and their identical bath_rate source."""
    try:
        snapshot = (ROOT / 'experiments/results/kondo_physics_comparison_20261213/'
                    'source_snapshot/src/physics/kondo_bath.py').read_bytes()
        head = (ROOT / 'src/physics/kondo_bath.py').read_bytes()
        if digest(snapshot) == digest(head) and digest(snapshot) in BATH_HASHES:
            archive = ROOT / 'notes/research_20261215/bath_sources/kondo_bath_58ecb0e.txt'
            try:
                head = archive.read_bytes()
            except OSError:
                return False
            if {digest(snapshot), digest(head)} != BATH_HASHES:
                return False
        if {digest(snapshot), digest(head)} != BATH_HASHES:
            head = subprocess.check_output(
                ['git', 'show', 'HEAD:src/physics/kondo_bath.py'],
                cwd=ROOT, stderr=subprocess.DEVNULL)
        if {digest(snapshot), digest(head)} != BATH_HASHES:
            return False
        for data in (snapshot, head):
            source = data.decode('utf-8')
            nodes = [x for x in ast.parse(source).body
                     if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and x.name == 'bath_rate']
            if len(nodes) != 1 or nodes[0].decorator_list:
                return False
            node = nodes[0]
            function = ''.join(source.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])
            if digest(function.encode('utf-8')) != BATH_RATE_HASH:
                return False
        return True
    except (OSError, UnicodeError, SyntaxError, subprocess.SubprocessError):
        return False


def digest_target(study: str, keys: list[str]) -> tuple[str, str] | None:
    """Known manifest links; no other hash differences are exempt."""
    if len(keys) == 2 and keys[0] in ('raw_sha256', 'rows_sha256'):
        return study, keys[1]
    links = {
        ('calibration_inputs', 'raw_archive_sha256'): ('calibration_inputs', 'rows.npz'),
        ('calibration_training', 'input_fit_archive_sha256'): ('calibration_inputs', 'rows.npz'),
        ('calibration', 'input_fit_archive_sha256'): ('calibration_inputs', 'rows.npz'),
        ('calibration_training', 'input_manifest_sha256'): ('calibration_inputs', 'manifest.json'),
        ('calibration', 'frozen_training_manifest_sha256'):
            ('calibration_training', 'manifest.json'),
    }
    return links.get((study, keys[0])) if len(keys) == 1 else None


# Files registered by each frozen study; no manifest may nominate arbitrary paths.
REGISTERED = {
    'calibrated': {'control.npz', *(f'seed_{x}.npz' for x in (152611, 152612, 152613))},
    'probe': {'cases.npz', 'observations.npz', 'forecasts.npz'},
    'window': {f'seed_{x}.npz' for x in (152651, 152652, 152653)},
    'adaptive': {'library.npz', *(f'seed_{x}.npz' for x in (152711, 152712, 152713))},
    'assumptions': {f'seed_{x}.npz' for x in (152731, 152732, 152733)},
    'calibration_inputs': {'rows.npz'},
    'calibration_training': {'development.npz', 'model.json', 'summary.json'},
    'calibration': {'model.json', 'summary.json',
                    *(f'seed_{x}.npz' for x in (152751, 152752, 152753))},
    'preparation_final': {'summary.json', *(f'seed_{x}.npz' for x in (152771, 152772, 152773))},
    'preparation_readout_final': {
        'control.npz', 'summary.json',
        *(f'seed_{x}.npz' for x in (152801, 152802, 152803))},
}


def registered_path(root: Path, study: str, name: str, files: dict) -> Path:
    """Resolve only registered, compared files without following a file symlink."""
    if (name not in REGISTERED[study] | {'manifest.json'} or name not in files
            or Path(name).name != name):
        raise ValueError('unregistered manifest target')
    folder = root / study
    path = folder / name
    if (folder.is_symlink() or path.is_symlink()
            or folder.resolve().parent != root.resolve()
            or path.resolve().parent != folder.resolve()):
        raise ValueError('manifest target escapes study')
    return path


def local_links(manifest: dict, study: str) -> dict:
    """Return archive/model/summary hashes that address this study's files."""
    links = {}
    for key in ('raw_sha256', 'raw_archive_sha256', 'rows_sha256'):
        value = manifest.get(key)
        if isinstance(value, dict):
            links.update(value)
        elif key == 'raw_archive_sha256' and study == 'calibration_inputs' and value:
            links['rows.npz'] = value
    for key, filename in (('model_sha256', 'model.json'), ('summary_sha256', 'summary.json')):
        if key in manifest:
            links[filename] = manifest[key]
    return links


def assess_science(reference: Path, rerun: Path, results: dict) -> tuple[str, list]:
    """Accept only independently authenticated, explained digest differences."""
    checks = []
    bath_ok = None
    for study, result in results.items():
        ok = not (result['missing'] or result['extra'] or result['status'] == 'unavailable')
        for name, record in result['files'].items():
            if record.get('error'):
                ok = False
                continue
            if record.get('differences'):
                ok = False
            if name == 'manifest.json':
                try:
                    manifests = [json.loads((root / study / name).read_text())
                                 for root in (reference, rerun)]
                    sides = zip((reference, rerun), manifests, ('reference', 'rerun'))
                    for root, manifest, side in sides:
                        for target, expected in local_links(manifest, study).items():
                            path = registered_path(root, study, target, result['files'])
                            actual = digest(path.read_bytes())
                            valid = expected == actual
                            checks.append({'study': study, 'file': name, 'target': target,
                                           'side': side, 'expected_sha256': expected,
                                           'actual_sha256': actual, 'verified': valid,
                                           'reason': 'local archive or output digest'})
                            ok = ok and valid
                except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                    checks.append({'study': study, 'file': name, 'verified': False,
                                   'reason': 'local digest unavailable'})
                    ok = False
            for issue in record.get('digest_differences', []):
                keys = issue.removesuffix(': value').split('/')[1:]
                check = {'study': study, 'file': name, 'field': '/' + '/'.join(keys),
                         'verified': False}
                try:
                    if name != 'manifest.json' or not issue.endswith(': value'):
                        raise ValueError('unknown digest difference')
                    manifests = [json.loads((root / study / name).read_text())
                                 for root in (reference, rerun)]
                    values = []
                    for manifest in manifests:
                        value = manifest
                        for key in keys:
                            value = value[key]
                        values.append(value)
                    check['reference_sha256'], check['rerun_sha256'] = values
                    if keys == ['kondo_bath_file_sha256']:
                        if bath_ok is None:
                            bath_ok = bath_proof()
                        check['reason'] = 'authenticated source versions and identical bath_rate'
                        check['bath_rate_sha256'] = BATH_RATE_HASH
                        check['verified'] = (bath_ok and set(values) == BATH_HASHES and
                            all(x.get('bath_rate_source_sha256') == BATH_RATE_HASH
                                for x in manifests))
                    else:
                        target = digest_target(study, keys)
                        if target is None:
                            raise ValueError('unknown digest link')
                        target_study, target_file = target
                        parent = results.get(target_study)
                        if (parent is None or (target_study != study and
                                parent.get('scientific_status') != 'match')):
                            raise ValueError('parent study not verified')
                        actual = [digest(registered_path(
                            root, target_study, target_file, parent['files']).read_bytes())
                            for root in (reference, rerun)]
                        check['actual_sha256'] = actual
                        target_record = parent['files'][target_file]
                        if target_file.endswith('.npz'):
                            check['reason'] = (
                                'archive links verified; only computation timing differs')
                            valid_target = (not target_record.get('error') and
                                not target_record.get('differences') and
                                bool(target_record.get('timing_differences')))
                        else:
                            check['reason'] = (
                                'manifest links verified; parent scientific comparison passed')
                            valid_target = (target_study != study and
                                            parent.get('scientific_status') == 'match')
                        check['verified'] = values == actual and valid_target
                except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                    check['reason'] = 'missing, invalid, unverified or unsupported digest link'
                checks.append(check)
                if not check['verified']:
                    ok = False
        result['scientific_status'] = 'match' if ok else 'different'
    return ('match' if all(x['scientific_status'] == 'match' for x in results.values())
            else 'different'), checks


def compare(reference: Path, rerun: Path, studies: list[str]) -> dict:
    validate_inputs(reference, rerun, studies)
    results = {name: compare_study(reference, rerun, name)
               for name in STUDIES if name in studies}
    scientific_status, checks = assess_science(reference, rerun, results)
    integrity_ok = (all(c['verified'] for c in checks)
                    and all(not x['missing'] and not x['extra'] and x['files']
                            and x['status'] != 'unavailable'
                            and not any('error' in f for f in x['files'].values())
                            for x in results.values()))
    return {'status': 'match' if integrity_ok and all(
                x['status'] == 'match' for x in results.values()) else 'different',
            'scientific_status': scientific_status if integrity_ok else 'different',
            'integrity_status': 'verified' if integrity_ok else 'failed',
            'integrity_checks': checks,
            'comparison': 'Uncompressed NPY bytes including headers; JSON values exact.',
            'timing_allowlist': {k: sorted(v) for k, v in TIMINGS.items()},
            'note': ('calibration_inputs reference reused 600 pilot rows; rerun values are '
                     'compared without exemption even if fitted again.'),
            'studies': results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--rerun', type=Path, required=True)
    parser.add_argument('--study', choices=STUDIES, action='append',
                        help='repeat to select studies')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scientific', action='store_true',
                        help='use scientific status for exit code')
    args = parser.parse_args()
    output = args.output.resolve()
    if any(output.is_relative_to((ROOT / x).resolve()) for x in ('experiments/results', 'notes')):
        parser.error('output must be outside experiments/results and notes')
    studies = list(dict.fromkeys(args.study or STUDIES))
    try:
        validate_inputs(args.reference, args.rerun, studies, output)
    except ValueError as error:
        parser.error(str(error))
    with output.open('x') as out:
        report = compare(args.reference, args.rerun, studies)
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    if report['scientific_status' if args.scientific else 'status'] != 'match':
        parser.exit(1, 'differences or unavailable studies; see report\n')


if __name__ == '__main__':
    main()
