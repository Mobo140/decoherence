"""Architecture and control learning rates are chosen on validation only."""
import json

import numpy as np
import pytest

from src import pipeline, studies
from src.persistence.json_io import write_json


def initialize(tmp_path, groups=None):
    recipe = tmp_path / 'recipe.json'; recipe.write_text('{}')
    source = tmp_path / 'source.npz'; source.write_bytes(b'only hashed in this test')
    configs = {a: pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(''), 'transformer')
               for a in ('control1', 'control2', 'loop1', 'loop2')}
    root = tmp_path / 'study'
    studies.initialize(root, source={1: source, 2: source},
        data_spec=pipeline.RecipeDataSpec(str(recipe)), configs=configs,
        test_seeds={1: 10, 2: 20}, implementation=[], baseline='control1', n_boot=10,
        comparison_groups=groups)
    return root


def test_control_is_tuned_on_validation_before_fresh_test(tmp_path):
    root = initialize(tmp_path, {'control': ['control1', 'control2'], 'loop': ['loop1', 'loop2']})
    for seed in (1, 2):
        (root / str(seed)).mkdir()
        write_json(root / str(seed) / 'validation.json', [dict(seed=seed, arm=a, mae=v)
                   for a, v in [('control1', 4.), ('control2', 2.), ('loop1', 3.), ('loop2', 1.)]])
    studies.freeze(root)
    selected = json.loads((root / 'selection.json').read_text())
    assert selected['selected'] == 'loop2'
    assert selected['baseline'] == 'control2'
    assert selected['selected_by_group'] == {'control': 'control2', 'loop': 'loop2'}
    assert not list(root.rglob('fresh_test.npz'))


def test_groups_must_be_an_exact_partition(tmp_path):
    with pytest.raises(ValueError, match='partition'):
        initialize(tmp_path, {'x': ['control1', 'control1']})


def test_paired_contrast_uses_validation_selected_control(tmp_path, toy_dataset, monkeypatch):
    root = tmp_path
    (root / '1').mkdir()
    write_json(root / 'selection.json', dict(baseline='control2'))
    ds = toy_dataset
    ds.trajectory_id = np.arange(len(ds.sequences))
    p = dict(configs={a: {} for a in ('control1', 'control2', 'loop')}, baseline='control1', n_boot=10)
    monkeypatch.setattr(studies, 'read', lambda _: p)
    monkeypatch.setattr(studies, 'fresh_test', lambda *_: ds)
    monkeypatch.setattr(studies, 'development', lambda *_: ds)
    class Store:
        def __init__(self, _): pass
        def load(self, arm): return arm
    monkeypatch.setattr(studies, 'PickleModelStore', Store)
    offsets = dict(control1=10., control2=1., loop=2.)
    monkeypatch.setattr(studies.backtest, 'predict_windows',
        lambda arm, d, idx: (d.t_decoh_abs[idx] + offsets[arm], np.zeros(len(idx))))
    studies.evaluate(root, 1)
    rows = json.loads((root / '1' / 'test.json').read_text())
    assert {r['arm']: r['delta_mae'] for r in rows} == pytest.approx(dict(control1=9., control2=0., loop=1.))


def test_prebuilt_heldout_requires_frozen_selection_and_unchanged_archive(tmp_path, toy_dataset):
    from src.blocks.cli import save_dataset
    from src.data.recipe_streaming import take_rows
    recipe = tmp_path / 'recipe.json'; recipe.write_text('{}')
    source = tmp_path / 'source.npz'; source.write_bytes(b'development archive')
    heldout = tmp_path / 'heldout.npz'
    save_dataset(heldout, take_rows(toy_dataset, toy_dataset.test_idx, test_only=True), {})
    root = tmp_path / 'study'
    config = pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(''), 'transformer')
    studies.initialize(root, source={1: source}, data_spec=pipeline.RecipeDataSpec(str(recipe)),
        configs={'control': config}, test_seeds={1: 2}, implementation=[], baseline='control',
        test_source={1: heldout})
    with pytest.raises(FileNotFoundError):
        studies.fresh_test(root, 1)
    write_json(root / 'selection.json', dict(protocol_sha256=studies.digest(root / 'protocol.json')))
    actual = studies.fresh_test(root, 1)
    assert len(actual.test_idx) == len(toy_dataset.test_idx)
    assert not len(actual.train_idx) and not len(actual.val_idx)
    heldout.write_bytes(heldout.read_bytes() + b'mutation')
    with pytest.raises(ValueError, match='Held-out archive changed'):
        studies.fresh_test(root, 1)
