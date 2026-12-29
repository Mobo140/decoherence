import shutil
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts import render_fixed_comparisons as figures


def test_effect_crosscheck_rejects_altered_values(monkeypatch):
    expected = {'estimate': 1., 'percentile_95': [.5, 1.5],
                'bonferroni_confidence': .975, 'bonferroni_interval': [.4, 1.6]}
    monkeypatch.setattr(figures, 'bootstrap_contrast', lambda *args, **kwargs: expected)
    cohorts = [{'ids': np.arange(2), 'losses': {'a': np.array([2., 2.]), 'b': np.ones(2)}}]
    figures.check_effect(expected, cohorts, ('a', 'b'), .975)
    with pytest.raises(ValueError, match='disagrees'):
        figures.check_effect({**expected, 'estimate': 2.}, cohorts, ('a', 'b'), .975)


def test_mean_values_are_in_separate_aligned_column():
    fig = plt.figure(figsize=(6, 3))
    grid = fig.add_gridspec(1, 2, width_ratios=(1, .5))
    data = [{'cohorts': np.array([.4, .5, .6]), 'mean': .5, 'sd': .1}]
    chart = figures.grid_panel(fig, grid, 'A', ['Method'], 'en', data)
    text_axis = fig.axes[1]
    assert [text.get_text() for text in text_axis.texts] == ['0.500']
    assert chart.get_xlim()[0] <= .4 and chart.get_xlim()[1] >= .6
    plt.close(fig)


def test_preview_and_exclusive_output_guard(tmp_path, monkeypatch):
    with pytest.raises(FileExistsError):
        figures.render(tmp_path)
    with pytest.raises(ValueError, match='temporary directory'):
        figures.render(figures.ROOT/'non_temp_preview', preview=True)
    with pytest.raises(ValueError, match='frozen study'):
        figures.render(figures.ROOT/'experiments/results'/figures.STUDIES[0]/'new-folder')


def test_bilingual_vector_figures_have_embedded_truetype(tmp_path, monkeypatch):
    entry = {'cohorts': np.array([.4, .5, .6]), 'mean': .5, 'sd': .1}
    effect = {'estimate': -.05, 'percentile_95': [-.1, 0.],
              'bonferroni_interval': [-.12, .02]}
    single = {scenario: {'records': [entry]*4,
                         'effects': {f'{a}_minus_{b}': effect for a, b in figures.SINGLE_PAIRS}}
              for scenario in ('A', 'B', 'C')}
    data = {'single': single, 'dimer': {'control480': np.array([19., 18., 19.]),
                                        'large3200': np.array([15., 16., 15.])},
            'dimer_effects': {f'{a}_minus_{b}': effect for a, b in figures.DIMER_PAIRS}}
    monkeypatch.setattr(figures, 'prepare', lambda path: data)
    out = tmp_path/'figures'
    figures.render(out, preview=True)
    assert len(list(out.glob('*.pdf'))) == 6 and len(list(out.glob('*.png'))) == 6
    if shutil.which('pdffonts'):
        for path in out.glob('*.pdf'):
            info = subprocess.check_output(['pdffonts', str(path)], text=True)
            assert 'Type 3' not in info and 'TrueType' in info
