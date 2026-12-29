import json

import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pytest

from scripts import dimer_target_only_study as study
from scripts import render_dimer_target_only as render
from src.visualization.publication import apply_publication_style


def synthetic_archive(root):
    root.mkdir()
    rows = []
    hashes = {}
    for seed in render.SEEDS['final']:
        rng = np.random.default_rng(seed)
        n = 432
        truth = rng.uniform(30, 200, n)
        preds = truth[:, None] + rng.normal(3, 10, (n, 5))
        data = {'truth': truth, 'predictions': preds,
                'states': rng.normal(size=(n, 4, 4)),
                'strata': np.repeat(np.array([(j, k) for j in range(3) for k in range(3)]), 48, axis=0),
                'state_index': np.tile(np.arange(48), 9),
                'J_hat': rng.uniform(.4, 1.2, (n, 5)), 'k_hat': rng.uniform(0, 1, (n, 5)),
                'fallback': np.zeros((n, 5), dtype=bool), 'converged': np.ones((n, 5), dtype=bool)}
        path = root/f'seed_{seed}.npz'
        np.savez_compressed(path, **data)
        hashes[path.name] = render.sha(path)
        rows.append((seed, data))
    summary_path = root/'summary.json'
    summary_path.write_text(json.dumps(study.summarize(rows)))
    manifest = {'phase': 'final', 'seeds': list(render.SEEDS['final']), 'n_per_stratum_seed': 48,
                'budget': 63000, 'methods': list(render.METHODS), 'outcome_order': ['++', '+-', '-+', '--'],
                'design': {'R20': [3600, 3780, 34020], 'T20': [4127, 4873], 'T9': [7000],
                           'R160': [5400, 2520, 22680], 'Known': [9000]},
                'shots_time': {'R20': 682290, 'T20': 682220, 'T9': 42000, 'R160': 3630060, 'Known': 0},
                'delay_max': {'R20': 20, 'T20': 20, 'T9': 1.5, 'R160': 160, 'Known': 0},
                'boundary_tolerance': 1e-8, 'g': .1, 'theta': .2,
                'raw_sha256': hashes, 'summary_sha256': render.sha(summary_path)}
    (root/'manifest.json').write_text(json.dumps(manifest))


def test_render_and_reject_corruption(tmp_path):
    root = tmp_path/'input'
    synthetic_archive(root)
    errors = render.load_data(root)
    assert errors.shape == (1296, 2)
    out = tmp_path/'output'
    render.render(root, out, preview=True)
    assert {p.name for p in out.iterdir()} == ({f'dimer_target_only_{lang}.{ext}'
                                                for lang in ('ru', 'en') for ext in ('pdf', 'png')}
                                               | {'dimer_target_comparison.json'})
    assert json.loads((out/'dimer_target_comparison.json').read_text())['n'] == 1296
    with pytest.raises(ValueError, match='new'):
        render.render(root, out)
    (root/'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='hash'):
        render.load_data(root)


@pytest.mark.parametrize('language', ['ru', 'en'])
def test_visible_text_fits_and_data_are_not_truncated(tmp_path, monkeypatch, language):
    rng = np.random.default_rng(42)
    errors = np.abs(rng.normal(size=(1296, 2)))*10
    errors[0] = [0, 3000]
    apply_publication_style()
    monkeypatch.setattr(plt, 'close', lambda fig: None)
    render.plot(errors, language, tmp_path, preview=True)
    fig = plt.gcf()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(match=Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(renderer)
            assert box.x0 >= fig.bbox.x0-1 and box.x1 <= fig.bbox.x1+1, text.get_text()
            assert box.y0 >= fig.bbox.y0-1 and box.y1 <= fig.bbox.y1+1, text.get_text()
    expected = ['С эталонами', 'Без эталонов'] if language == 'ru' else ['With references', 'Target only']
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == expected
    assert fig.axes[1].get_xlabel() == expected[0]
    assert fig.axes[1].get_ylabel() == expected[1]
    if language == 'ru':
        assert fig.axes[0].get_ylabel() == 'Доля состояний'
        assert [x.get_text() for x in fig.axes[0].get_yticklabels()] == [
            '0,0', '0,2', '0,4', '0,6', '0,8', '1,0']
    else:
        assert fig.axes[0].get_ylabel() == 'Fraction of states'
        assert fig.axes[0].get_title(loc='left') == 'A   Error distribution'
    assert fig.axes[0].get_xlim()[1] >= 3000
    assert fig.axes[1].get_ylim()[1] >= 3000
    assert fig.axes[1].get_xlim() == fig.axes[1].get_ylim()
    monkeypatch.undo()
    plt.close(fig)


def test_guard_and_ticks(tmp_path):
    assert render.tick_values(1000) == [0, 1, 10, 100, 1000]
    with pytest.raises(ValueError):
        render.plot(np.array([[np.nan, 1.]]), 'en', tmp_path)


def test_descriptive_comparison_uses_exact_ties():
    errors = np.array([[1., 2.], [3., 1.], [4., 4.], [2., np.nextafter(2., 3.)]])
    result = render.descriptive_summary(errors)
    assert result['n'] == 4
    assert result['R20_strictly_better'] == 2
    assert result['T20_strictly_better'] == 1
    assert result['ties'] == 1
    assert result['median_abs_error_R20'] == 2.5
    assert result['median_abs_error_T20'] == 2.
    assert result['median_paired_difference_T20_minus_R20'] == np.median(errors[:, 1]-errors[:, 0])
