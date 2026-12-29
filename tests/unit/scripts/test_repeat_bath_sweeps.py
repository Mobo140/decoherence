import csv
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import repeat_bath_sweeps as repeat


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_compare_matches_keys_not_row_order_and_reports_absolute_error(tmp_path, monkeypatch):
    monkeypatch.setitem(repeat.EXPECTED_ROWS, 'K3', 2)
    a = [{'interaction':'XXZ','kF_d':'0','seed':'11','t_max':'200','value':'2.0','flag':'True'},
         {'interaction':'TFIM','kF_d':'1','seed':'23','t_max':'200','value':'3.0','flag':'False'}]
    b = [dict(a[1]), dict(a[0])]
    b[0]['value'] = '3.25'
    left, right = tmp_path/'left.csv', tmp_path/'right.csv'
    write(left, a)
    write(right, b)
    result = repeat.compare(left, right, 'K3')
    assert result['matched_keys'] and result['rows'] == 2
    assert result['fields']['value']['max_absolute_difference'] == pytest.approx(.25)
    b[0]['flag'] = 'True'
    write(right, b)
    with pytest.raises(ValueError, match='categorical mismatch'):
        repeat.compare(left, right, 'K3')


def test_isolated_snapshot_loads_without_working_tree_src(tmp_path):
    script = ('import pathlib,sys; p=pathlib.Path(sys.argv[1]).resolve(); '
              'sys.path.insert(0,str(p)); import src,src.physics.kondo_bath as b; '
              'assert pathlib.Path(src.__file__).resolve().is_relative_to(p); '
              'assert callable(b.kondo_redfield_tensor) and callable(b.collective_lamb_shift)')
    subprocess.run([sys.executable, '-I', '-B', '-c', script, str(repeat.SNAPSHOT)],
                   cwd=tmp_path, check=True)


def test_snapshot_falls_back_to_checkout_when_archive_absent(tmp_path):
    current = tmp_path / 'src' / '__init__.py'
    current.parent.mkdir(parents=True)
    current.write_text('')
    assert repeat.select_snapshot(tmp_path) == tmp_path
    archived = tmp_path / 'experiments/results/kondo_physics_comparison_20261213/source_snapshot'
    (archived / 'src').mkdir(parents=True)
    (archived / 'src' / '__init__.py').write_text('')
    assert repeat.select_snapshot(tmp_path) == archived


def test_exclusive_output_and_protected_locations(tmp_path):
    with pytest.raises(FileExistsError):
        repeat.run(tmp_path)
    with pytest.raises(ValueError, match='outside saved'):
        repeat.run(repeat.ROOT/'experiments/results/blocked-new')


def test_preserved_archive_has_lf_only_and_complete_grid():
    path = repeat.SOURCES/'k3_archive.csv'
    assert b'\r' not in path.read_bytes()
    assert len(repeat.read_table(path)) == 54


def test_relative_output_is_resolved_before_child_execution(tmp_path, monkeypatch):
    seen = []
    def fake_execute(kind, output):
        seen.append(output)
        output.write_text('data')
        return {'stdout': '', 'stderr': ''}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(repeat, 'execute', fake_execute)
    monkeypatch.setattr(repeat, 'compare', lambda *args: {'matched_keys': True})
    repeat.run(Path('relative-output'))
    assert len(seen) == 3
    assert all(path.is_absolute() and path.parent == tmp_path/'relative-output' for path in seen)
    assert (tmp_path/'relative-output'/'comparison.json').is_file()
    import json
    report = json.loads((tmp_path/'relative-output'/'comparison.json').read_text())
    assert report['source_kind'] in ('current', 'historical_snapshot')


def test_nonfinite_numeric_values_and_allowed_missing_censored(tmp_path, monkeypatch):
    monkeypatch.setitem(repeat.EXPECTED_ROWS, 'K3', 1)
    row = {'interaction':'XXZ','kF_d':'0','seed':'11','t_max':'200',
           'max_state_distance':'nan','positive':'True'}
    left, right = tmp_path/'left.csv', tmp_path/'right.csv'
    write(left, [row])
    write(right, [row])
    with pytest.raises(ValueError, match='nonfinite'):
        repeat.compare(left, right, 'K3')
    row['max_state_distance'] = 'inf'
    write(left, [row])
    write(right, [row])
    with pytest.raises(ValueError, match='nonfinite'):
        repeat.compare(left, right, 'K3')
    repeat.validate_numeric_fields({'T2E': '', 'censored': 'True'})
    with pytest.raises(ValueError, match='empty'):
        repeat.validate_numeric_fields({'T2E': '', 'censored': 'False'})
    repeat.validate_numeric_fields({'bandwidth': '', 'model': 'dissipative'})
