"""E5 must retain physical identity after window subsampling and permutation."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.paper1 import e5_inverse_baseline as e5
from src.data import scenarios
from src.simulation.simulator import QuTipSimulator


def test_inverse_targets_and_forward_configs_follow_explicit_ids(monkeypatch):
    configs = scenarios.build_configs(n_per_scenario=4, seed=7)['B']
    ids = np.array([3, 0, 3, 2, 1, 0])
    ds = SimpleNamespace(trajectory_id=ids, sequences=np.zeros((6, 3, 5)),
        train_idx=np.array([2, 0, 5]), test_idx=np.array([4, 3]),
        t_decoh_abs=np.array([8., 4., 8., 6., 7., 4.]), t_obs=np.ones(6),
        censored=np.zeros(6, dtype=bool))
    trained, forecast = [], []
    class Reconstructor:
        def __init__(self, _): pass
        def train_gamma_reconstruction(self, x, y, **kwargs): trained.append(y)
        def predict_t2(self, window, config, t_obs):
            forecast.append(config)
            return 5.
    monkeypatch.setattr(e5, 'GammaReconstructorPredictor', Reconstructor)
    row = e5._inverse_row(None, configs, ds, .1, 1)
    np.testing.assert_array_equal(trained[0], e5._extract_gamma_targets([configs[3], configs[3], configs[0]]))
    assert forecast == [configs[1], configs[2]]
    assert row['failures'] == 0
    ds.trajectory_id = np.array([], dtype=int)
    with pytest.raises(ValueError, match='explicit'):
        e5._inverse_row(None, configs, ds, .1, 1)


def test_inverse_fallback_and_bound_use_training_labels_only(monkeypatch):
    configs = scenarios.build_configs(n_per_scenario=3, seed=7)['B']
    ds = SimpleNamespace(trajectory_id=np.arange(3), sequences=np.zeros((3, 3, 5)),
        train_idx=np.array([0, 1]), test_idx=np.array([2]),
        t_decoh_abs=np.array([4., 8., 1000.]), t_obs=np.array([1., 1., 2.]),
        censored=np.zeros(3, dtype=bool))
    class Broken:
        def __init__(self, _): pass
        def train_gamma_reconstruction(self, *args, **kwargs): pass
        def predict_t2(self, *args): raise RuntimeError('solver failed')
    monkeypatch.setattr(e5, 'GammaReconstructorPredictor', Broken)
    saved = []
    row = e5._inverse_row(None, configs, ds, .1, 1,
                         on_prediction=lambda *args: saved.append(args[3]))
    np.testing.assert_array_equal(saved[0], [6.])
    assert row['failures'] == 1


def test_one_qubit_normalized_crossing_does_not_depend_on_resampled_initial_state(single_thread):
    config = scenarios.build_configs(n_per_scenario=3, seed=11)['B'][0]
    simulator = QuTipSimulator()
    coeffs = np.asarray(config.dissipator.gamma_coeffs, dtype=np.float32)
    class Fixed(torch.nn.Module):
        def forward(self, x): return torch.as_tensor(coeffs).unsqueeze(0).repeat(len(x), 1)
    inverse = e5.GammaReconstructorPredictor(simulator)
    inverse._mlp = Fixed(); inverse._mean = np.zeros(15); inverse._std = np.ones(15)
    np.random.seed(123)
    truth = simulator.simulate(config).t_decoh
    np.random.seed(456)
    recovered = inverse.predict_t2(np.zeros((3, 5)), config)
    assert recovered == pytest.approx(truth, abs=1e-3)
