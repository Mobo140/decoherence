import dataclasses
import json

import numpy as np
import pytest

from scripts import single_qubit_initial_window as study
from src import pipeline
from src.blocks.evolve import States
from src.data.archives import load_dataset


def _states():
    grid = np.arange(31)*.1
    rho = [np.array([[.5, .4*np.exp(-t)], [.4*np.exp(-t), .5]], complex) for t in grid]
    return States(grid, rho)


def _data(n=20):
    states = _states()
    windows = np.stack([study.measured_window(states, np.random.default_rng(i))[0] for i in range(n)])
    return dict(windows=windows, times=np.full(n, 2.), crossing=np.linspace(3., 12., n),
                censored=np.zeros(n, bool), end=np.full(n, 20.), trajectory_id=np.arange(n))


def test_measurements_and_reconstruction_use_only_the_prescribed_past():
    states = _states()
    first, time = study.measured_window(states, np.random.default_rng(42))
    changed = States(states.times, states.rho[:20]+[np.full((2, 2), np.nan)]*11)
    second, _ = study.measured_window(changed, np.random.default_rng(42))
    np.testing.assert_array_equal(first, second)
    assert time == 2. and first.shape == (20, 5)
    np.testing.assert_allclose(first[:, 4], np.linalg.norm(first[:, :2], axis=1), atol=1e-7)
    np.testing.assert_allclose(first[:, 3], (1+(first[:, :3]**2).sum(axis=1))/2, atol=1e-7)
    assert not np.array_equal(first[:, 4], np.array([2*abs(r[0, 1]) for r in states.rho[:20]]))


def test_future_grid_length_cannot_change_past_measurement_rng():
    states = _states()
    short = States(states.times[:21], states.rho[:21])
    a, _ = study.measured_window(states, np.random.default_rng(42))
    b, _ = study.measured_window(short, np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)


def test_constant_rate_labels_match_the_analytical_lifetime():
    from src.data.scenarios import build_configs

    data = study.simulate_cohort('A', 3, 123)
    configs = build_configs(3, 123)['A']
    expected = [2/config.dissipator.gamma_const for config in configs]
    # Linear interpolation on dt=.1 has a small deterministic crossing error.
    np.testing.assert_allclose(data['crossing'], expected, rtol=0., atol=.002)
    assert data['windows'].shape == (3, 20, 5)
    assert not data['censored'].any()


def test_split_and_window_eligibility_do_not_depend_on_event_or_censoring():
    data = _data()
    first = study.as_dataset(data, 'B', split_seed=42, n_train=16)
    data['crossing'][:] = 1.
    data['censored'][::2] = True
    second = study.as_dataset(data, 'B', split_seed=42, n_train=16)
    for key in ('train_idx', 'val_idx', 'sequences', 'trajectory_id'):
        np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
    assert len(second.sequences) == 20 and second.censored.any()
    assert (second.remaining_time < 0).all()
    assert not set(second.train_idx) & set(second.val_idx)
    assert not second.context


def test_prepare_uses_training_cap_and_median_with_validation_outliers(tmp_path, monkeypatch):
    data = _data()
    order = np.random.default_rng(42).permutation(20)
    data['crossing'][order[16:]] = 1e6
    monkeypatch.setattr(study, 'read_design', lambda _: dict(n_development=20, development_seed=1,
                        split_seed=42, n_train=16))
    monkeypatch.setattr(study, 'simulate_cohort', lambda *args: data)
    study.prepare(tmp_path, 'A')
    ds = load_dataset(tmp_path/'development_A.npz')
    candidates = json.loads((tmp_path/'physical_selection_A.json').read_text())['candidates']
    for candidate in candidates:
        assert candidate['cap'] == float(ds.t_decoh_abs[ds.train_idx].max())
        assert candidate['median'] == float(np.median(ds.t_decoh_abs[ds.train_idx]))
        assert candidate['cap'] < 1e6


def test_censored_development_stops_before_supervised_fit(tmp_path, monkeypatch):
    data = _data(); data['censored'][0] = True
    monkeypatch.setattr(study, 'read_design', lambda _: dict(n_development=20, development_seed=1))
    monkeypatch.setattr(study, 'simulate_cohort', lambda *args: data)
    with pytest.raises(ValueError, match='Censored development'):
        study.prepare(tmp_path, 'A')
    assert not (tmp_path/'development_A.npz').exists()
    assert (tmp_path/'development_inputs_A.npz').exists()


@pytest.mark.usefixtures('single_thread')
@pytest.mark.parametrize('arm', study.ARMS)
def test_bilstm_training_scalers_ignore_validation_and_test_outliers(tmp_path, arm):
    from src.models.lstm_data import add_log
    from src.training.standardize import Standardizer

    ds = study.as_dataset(_data(24), 'A', split_seed=42, n_train=16)
    ds = dataclasses.replace(ds, val_idx=ds.val_idx[:4], test_idx=ds.val_idx[4:])
    cfg = pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(str(tmp_path/'unused.npz')), arm, epochs=1,
        model_overrides=(('hidden_size', 8), ('dropout', 0.), ('beta', 0.),
                         ('residual_output', arm == 'physics_lstm')))
    first = pipeline.fit_model(cfg, ds, 7)
    holdout = np.concatenate([ds.val_idx, ds.test_idx])
    windows = ds.sequences.copy(); windows[holdout] *= 100
    absolute = ds.t_decoh_abs.copy(); absolute[holdout] += 1e6
    second_ds = dataclasses.replace(ds, sequences=windows, t_decoh_abs=absolute,
                                  remaining_time=absolute-ds.t_obs)
    second = pipeline.fit_model(cfg, second_ds, 7)
    assert first.t_max == second.t_max == float(ds.t_decoh_abs[ds.train_idx].max())
    np.testing.assert_array_equal(first.feature_scaler.mean, second.feature_scaler.mean)
    np.testing.assert_array_equal(first.feature_scaler.std, second.feature_scaler.std)
    expected = Standardizer.fit(add_log(ds.sequences[ds.train_idx], ds.feature_names), axis=(0, 1))
    np.testing.assert_array_equal(first.feature_scaler.mean, expected.mean)
    for key in first.scalers:
        np.testing.assert_array_equal(first.scalers[key].mean, second.scalers[key].mean)
        np.testing.assert_array_equal(first.scalers[key].std, second.scalers[key].std)


def test_final_test_requires_all_fits_and_frozen_models(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'read_design', lambda _: {})
    monkeypatch.setattr(study, 'development', lambda *args: None)
    with pytest.raises(ValueError, match='27 fits'):
        study.freeze(tmp_path)
    assert not (tmp_path/'frozen_models.json').exists()
