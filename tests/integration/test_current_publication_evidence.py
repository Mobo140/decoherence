"""Current papers must not silently reintroduce target-selected experiments."""
from pathlib import Path
import json
import re

import numpy as np
import pytest

from scripts.audit_publication_results import point_metrics, paired_interval, audit
from src.application.experiment_catalog import CATALOG, CHAMPIONS, ARCHIVED_CHAMPIONS

ROOT = Path(__file__).resolve().parents[2]


def active_source(path, seen=None, base=None):
    seen = set() if seen is None else seen
    path = path.resolve()
    base = path.parent if base is None else base
    if path in seen:
        return ''
    seen.add(path)
    source = re.sub(r'(?<!\\)%[^\n]*', '', path.read_text())
    parts = [source]
    for name in re.findall(r'\\(?:input|include)\{([^{}]+)\}', source):
        # The report's Kondo appendix uses a documented literal directory macro.
        name = name.replace(r'\kddir', '').strip()
        child = path.parent / name
        if not child.suffix:
            child = child.with_suffix('.tex')
        if not child.exists():
            child = base / name
            if not child.suffix:
                child = child.with_suffix('.tex')
        parts.append(active_source(child, seen, base))
    return '\n'.join(parts)


@pytest.mark.parametrize('name', ['paper/paper_1/main.tex', 'paper/paper_2/main.tex',
                                  'paper/description_ru.tex'])
def test_active_publications_exclude_retired_evidence(name):
    seen = set()
    source = active_source(ROOT / name, seen)
    manifest = json.loads((ROOT / 'notes/retired_publication_sources_20261213.json').read_text())
    retired = manifest['removed_sources'] + manifest['redundant_valid_pilot_sources_removed']
    assert not {str(p.relative_to(ROOT)) for p in seen}.intersection(retired)
    for directory in ['kondo_schedule_check', 'kondo_large_training_20261212',
                      'kondo_feature_ablation_20261212', 'e5_matched_comparison_20261213']:
        assert directory not in source
    # Every active formula reference resolves, including equations in the report appendix.
    labels = set(re.findall(r'\\label\{([^{}]+)\}', source))
    references = set(re.findall(r'\\(?:eqref|ref)\{([^{}]+)\}', source))
    assert not references - labels


@pytest.mark.parametrize('name', ['paper/experiment_path_ru.tex', 'paper/advisor_summary_ru.tex'])
def test_original_acquisition_problem_is_explained(name):
    if name == 'paper/advisor_summary_ru.tex' and not (ROOT / name).exists():
        pytest.skip('The optional advisor note is kept outside the public checkout')
    source = (ROOT / name).read_text()
    assert r't_{\rm obs}<T_2' in source
    assert 'неизвестн' in source
    assert 'прошл' in source or 'будущ' in source


def test_archival_catalog_is_not_current_ml_evidence():
    assert CHAMPIONS == []
    assert all(not row['publication_eligible'] for row in ARCHIVED_CHAMPIONS)
    assert {e.id for e in CATALOG if e.publication_eligible} == {'R9', 'R28'}
    assert all(e.status != 'cited' for e in CATALOG)


def test_independent_metric_and_pair_conventions():
    actual = np.array([1., 2., 3.])
    prediction = np.array([2., 2., 2.])
    scores = point_metrics(actual, prediction)
    assert scores['mae'] == pytest.approx(2/3)
    assert scores['r2'] == 0
    weak = point_metrics(actual, np.array([3., 3., 3.]))
    assert weak['r2'] == -1.5  # Valid test R²; it is not squared correlation.
    assert scores['bias'] == 0
    assert scores['cost3'] == pytest.approx(4/3)
    delta, interval = paired_interval(actual, prediction, prediction, 4)
    assert delta == 0
    np.testing.assert_array_equal(interval, [0, 0])


def test_all_retained_predictions_reproduce_published_metrics_and_intervals(monkeypatch):
    archives = [
        ROOT / 'experiments/results/single_qubit_initial_window_20261213',
        ROOT / 'experiments/results/kondo_initial_size_20261213',
    ]
    present = [any(path.glob('predictions_*.npz')) for path in archives]
    if not any(present):
        pytest.skip('Publication prediction archives are not included in the source checkout')
    assert all(present), 'Prediction archives are incomplete'
    monkeypatch.chdir(ROOT)
    checked = audit()
    assert checked['single_qubit']['metric_rows_checked'] == 216
    assert checked['single_qubit']['intervals_checked'] == 135
    assert checked['kondo']['metric_rows_checked'] == 54
    assert checked['kondo']['intervals_checked'] == 27


@pytest.mark.parametrize('name,single', [
    ('paper/paper_1/single_initial_summary.tex', True),
    ('paper/single_qubit_initial_summary_ru.tex', True),
    ('paper/paper_2/kondo_initial_size_summary.tex', False),
    ('paper/kondo_initial_size_results_ru.tex', False),
])
def test_english_and_russian_summary_tables_match_independent_audit(name, single):
    checked = json.loads((ROOT / 'notes/publication_numerical_audit_20261213.json').read_text())
    rows = []
    for line in (ROOT / name).read_text().splitlines():
        cells = re.findall(r'\$(-?[\d.]+)\\pm(-?[\d.]+)\$', line)
        if cells:
            rows.append(cells)
    if single:
        arms = ['physics', 'lstm_only', 'physics_feature', 'physics_lstm', 'median']
        expected = [checked['single_qubit']['aggregates'][scenario][arm]
                    for scenario in 'ABC' for arm in arms]
        metrics, digits = ['mae', 'r2', 'cost3'], [3, 3, 3]
    else:
        arms = ['control480', 'large3200', 'physics_control480', 'physics_large3200',
                'median_control480', 'median_large3200']
        expected = [checked['kondo']['aggregates']['None'][arm] for arm in arms]
        metrics, digits = ['mae', 'r2', 'bias', 'cost3'], [2, 3, 2, 2]
    assert len(rows) == len(expected)
    for cells, values in zip(rows, expected):
        assert len(cells) == len(metrics)
        for (mean, sd), metric, precision in zip(cells, metrics, digits):
            assert mean == f"{values[metric]['mean']:.{precision}f}"
            assert sd == f"{values[metric]['physical_sd']:.{precision}f}"
