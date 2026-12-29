import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from scripts import dimer_joint_budget as joint_runner
from scripts import dimer_shared_budget as shared_runner
from scripts import render_dimer_joint_budget as render
from src.visualization.publication import apply_publication_style


def write_fixture(root, seed, data, summary, shared):
    root.mkdir()
    name = f'seed_{seed}.npz'
    np.savez_compressed(root/name, **data)
    (root/'summary.json').write_text(json.dumps(summary))
    manifest = {'phase': 'final', 'seeds': [seed], 'raw_sha256': {name: render.sha(root/name)},
                'summary_sha256': render.sha(root/'summary.json')}
    if shared:
        manifest.update(budget_per_target=63000, budget_per_block=252000, members_per_block=4,
                        scenario_order=['stable', 'drift'], method_order=['L', 'P', 'S'])
    else:
        manifest['budgets'] = [6300, 63000]
    (root/'manifest.json').write_text(json.dumps(manifest))


def test_prepare_hashes_and_render(tmp_path, monkeypatch):
    plan = {'overall': {'fraction': .2, 'ratio': .5, 'delay': 80},
            'early': {'fraction': .4, 'ratio': .25, 'delay': 20}}
    seed = 19876
    monkeypatch.setattr(render, 'JOINT_SEEDS', (seed,))
    monkeypatch.setattr(render, 'SHARED_SEEDS', (seed,))
    jd = joint_runner.final_seed(seed, 1, plan, grid=False)
    sd = shared_runner.generate_seed(seed, 1)
    write_fixture(tmp_path/'joint', seed, jd, joint_runner.summarize_final({seed: jd}, 'final'), False)
    write_fixture(tmp_path/'shared', seed, sd, shared_runner.summarize({seed: sd}), True)
    a, b = render.prepare(tmp_path/'joint', tmp_path/'shared')
    assert len(a) == 3 and len(b) == 4
    out = tmp_path/'new'
    render.render(tmp_path/'joint', tmp_path/'shared', out, preview=True)
    assert {p.name for p in out.iterdir()} == {f'dimer_joint_budget_{lang}.{ext}'
                                               for lang in ('en', 'ru') for ext in ('pdf', 'png')}
    with pytest.raises(ValueError, match='new'):
        render.render(tmp_path/'joint', tmp_path/'shared', out, preview=True)
    (tmp_path/'joint'/'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='hash'):
        render.prepare(tmp_path/'joint', tmp_path/'shared')


def test_number_and_wide_negative_intervals(tmp_path):
    assert render.number(-.003, 'ru') == '−0,003'
    assert render.number(.316, 'en') == '+0.316'
    records = [{'estimate': x, 'ci95': [x-8, x+12]} for x in (-1, 0, 3, 5)]
    apply_publication_style()
    render.plot((records[:3], records), 'ru', tmp_path, preview=True)
    assert (tmp_path/'dimer_joint_budget_ru.pdf').stat().st_size > 1000
    assert not plt.get_fignums()


@pytest.mark.parametrize('language', ['en', 'ru'])
def test_text_fits_figure_and_shared_fraction_encodings(tmp_path, monkeypatch, language):
    from matplotlib.text import Text

    records = [{'estimate': x, 'ci95': [x-1, x+1]} for x in (-1, 0, 3, 5)]
    apply_publication_style()
    monkeypatch.setattr(plt, 'close', lambda fig: None)
    render.plot((records[:3], records), language, tmp_path)
    fig = plt.gcf()
    fig.canvas.draw()
    canvas = fig.canvas.get_renderer()
    bounds = fig.bbox
    for text in fig.findobj(match=Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(canvas)
            assert box.x0 >= bounds.x0 - 1 and box.x1 <= bounds.x1 + 1, text.get_text()
            assert box.y0 >= bounds.y0 - 1 and box.y1 <= bounds.y1 + 1, text.get_text()
    lines = [line for line in fig.axes[1].lines if line.get_marker() in ('o', 's')]
    assert [line.get_marker() for line in lines] == ['o', 's', 'o', 's']
    assert lines[0].get_color() == lines[2].get_color()
    assert lines[1].get_color() == lines[3].get_color()
    monkeypatch.undo()
    plt.close(fig)
