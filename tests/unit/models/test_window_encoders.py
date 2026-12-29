"""Depth recurrence preserves the observation and persistence contracts."""
import copy

import numpy as np
import pytest
import torch

from src.evaluation.backtest import predict_windows
from src.models.transformer import TransformerNet, TransformerPredictor
from src.models.window_encoders import DepthTransformerNet, WindowEncoderPredictor
from src.persistence.stores import PickleModelStore, infer_predictor_kind
from src.training import trainer

pytestmark = pytest.mark.usefixtures('single_thread')
SMALL = dict(d_model=16, n_heads=2, n_layers=1, dim_ff=32, dropout=0., risk_weight=0.)


def fit(model, ds, epochs=2):
    return trainer.train(model, ds, epochs=epochs, batch_size=8, lr=.001, seed=7)


def test_one_loop_is_bit_exact_before_and_after_training(toy_dataset):
    original = fit(TransformerPredictor(**SMALL), toy_dataset)
    recurrent = fit(WindowEncoderPredictor(**SMALL, passes=1), toy_dataset)
    np.testing.assert_array_equal(
        predict_windows(original, toy_dataset, toy_dataset.test_idx)[0],
        predict_windows(recurrent, toy_dataset, toy_dataset.test_idx)[0])
    for key, value in original.net.state_dict().items():
        torch.testing.assert_close(value, recurrent.net.state_dict()[key], rtol=0, atol=0)
    assert torch.count_nonzero(recurrent.net.step_code[:, 0]) == 0


def test_shared_parameters_and_gradients_flow_through_every_pass():
    a = DepthTransformerNet(3, 16, 2, 32, 0., 1, True)
    b = DepthTransformerNet(3, 16, 2, 32, 0., 4, True)
    c = DepthTransformerNet(3, 16, 2, 32, 0., 4, False)
    size = lambda m: sum(p.numel() for p in m.parameters())
    assert size(a) == size(b) < size(c)
    visits = []
    handle = b.encoder.layers[0].register_full_backward_hook(lambda *args: visits.append(1))
    b.train()
    b(torch.randn(2, 20, 3))[0].sum().backward()
    handle.remove()
    assert len(visits) == 4
    assert all(torch.isfinite(p.grad).all() for p in b.encoder.parameters() if p.grad is not None)


def test_tied_and_untied_match_when_layer_weights_are_identical():
    a = DepthTransformerNet(3, 16, 2, 32, 0., 4, True).eval()
    b = DepthTransformerNet(3, 16, 2, 32, 0., 4, False).eval()
    state = a.state_dict()
    for k in range(1, 4):
        state.update({key.replace('encoder.layers.0.', f'encoder.layers.{k}.'): value
                      for key, value in list(state.items()) if key.startswith('encoder.layers.0.')})
    b.load_state_dict(state)
    x = torch.randn(2, 20, 3)
    with torch.no_grad():
        torch.testing.assert_close(a(x)[0], b(x)[0], rtol=0, atol=0)


@pytest.mark.parametrize('kind', ['looped', 'untied', 'tcn'])
def test_labels_outside_development_do_not_affect_fit_and_checkpoint(tmp_path, toy_dataset, kind):
    options = dict(SMALL, encoder_kind=kind, passes=1 if kind == 'tcn' else 2)
    clean = fit(WindowEncoderPredictor(**options), toy_dataset, 1)
    changed = copy.deepcopy(toy_dataset)
    for name in ('remaining_time', 't_decoh_abs', 'risk_labels'):
        getattr(changed, name)[changed.test_idx] = np.nan
    changed.metadata['latent_bath_parameter'] = 1e9
    dirty = fit(WindowEncoderPredictor(**options), changed, 1)
    expected = predict_windows(clean, toy_dataset, toy_dataset.test_idx)[0]
    np.testing.assert_array_equal(expected, predict_windows(dirty, toy_dataset, toy_dataset.test_idx)[0])
    assert dirty.target_scaler.mean == pytest.approx(toy_dataset.remaining_time[toy_dataset.train_idx].mean())
    store = PickleModelStore(tmp_path)
    store.save(clean, kind)
    (tmp_path / f'{kind}_kind.json').unlink()
    assert infer_predictor_kind(clean.state_bytes()) == 'WindowEncoderPredictor'
    loaded = store.load(kind)
    np.testing.assert_array_equal(expected, predict_windows(loaded, toy_dataset, toy_dataset.test_idx)[0])
    assert loaded.encoder_kind == kind
    assert loaded.predict(toy_dataset.sequences[0], 100., 1.).t_decoh_predicted >= 100.


@pytest.mark.parametrize('kwargs', [dict(passes=0), dict(passes=True), dict(encoder_kind='bad'),
                                   dict(n_layers=2), dict(encoder_kind='tcn', passes=2)])
def test_bad_encoder_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        WindowEncoderPredictor(**kwargs)


def test_efficiency_measurement_keeps_model_predictions_unchanged(toy_dataset):
    from src.evaluation.efficiency import benchmark_window_predictor
    model = fit(WindowEncoderPredictor(**SMALL, passes=2), toy_dataset, 1)
    idx = toy_dataset.val_idx
    before = predict_windows(model, toy_dataset, idx)[0]
    result = benchmark_window_predictor(model, toy_dataset.sequences[idx], toy_dataset.t_obs[idx],
                                        warmup=1, repeats=2)
    np.testing.assert_array_equal(before, predict_windows(model, toy_dataset, idx)[0])
    assert result['parameters'] > result['regression_path_parameters']
    assert result['process_peak_rss_bytes'] > result['parameter_bytes']
    assert result['end_to_end_batch1']['median_ms'] >= 0
