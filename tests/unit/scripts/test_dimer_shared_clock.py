import numpy as np
import pytest

from scripts.dimer_shared_clock import (FastMap, estimate_probe, forecast,
                                        ou_exposure, rng_for, sample_state, stratified_interval)
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.evaluation.dimer_probe import probe_delay, probe_probabilities
from src.physics.dimer_modes import DimerRates, ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time


@pytest.mark.parametrize('design', ['five', 'nine'])
def test_fast_map_exact_and_noiseless_reconstruction(design):
    J, k = .8, .37
    h = probe_delay(J)
    W = 1.17*h
    rates = dimer_rates(J, .1, .2, k)
    rho = sample_state(rng_for(42, 0), 'mixed')
    fast = FastMap(J, design)
    scaled = DimerRates(rates.gap, rates.d*W/h, rates.u*W/h, rates.q*W/h)
    exact = build_measurement_map(scaled, protocol_cells(design, h))
    probabilities = fast.probabilities(rho, rates, W)
    np.testing.assert_allclose(probabilities, exact.probabilities(rho), atol=1e-11)
    truth = coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)
    np.testing.assert_allclose(fast.estimate(probabilities, rates, W), truth, atol=1e-9)
    predicted, _ = forecast(truth, rates, W, h)
    assert predicted == pytest.approx(max(0, h + float(threshold_time(truth, rates)) - W))


def test_noiseless_probe_and_stationary_exposure_reproducibility():
    J, k = 1.2, .4
    h = probe_delay(J)
    w, crossing, censored = ou_exposure(rng_for(11, 0), h, 100.)
    assert (w, crossing, censored) == ou_exposure(rng_for(11, 0), h, 100.)
    fit_k, fit_w, unit_k, fallback, _ = estimate_probe(probe_probabilities(J, k, w)*1e9, J, h)
    assert not fallback
    assert fit_k == pytest.approx(k, abs=1e-8)
    assert fit_w == pytest.approx(w, abs=1e-7)
    assert 0 <= unit_k <= 1
    assert not censored


def test_fallback_and_invalid_observations():
    rates = dimer_rates(.4, .1, .2, .5)
    value, used = forecast(np.zeros(12), rates, 10., 10.)
    assert used and np.isfinite(value)
    with pytest.raises(ValueError, match='invalid cell counts'):
        FastMap(.4, 'five').estimate(np.zeros((5, 4)), rates, 10.)


def test_stratified_interval_handles_missing():
    delta = np.array([1., 1., 3., np.nan])
    strata = np.array([[1, 1], [1, 1], [1, 2], [1, 2]])
    assert stratified_interval(delta, strata, 123, 50) == pytest.approx([5/3, 5/3])


def test_exact_horizon_is_observed():
    from scripts.dimer_shared_clock import constant_crossing
    from src.physics.dimer_exposure import invert_exposure
    grid = np.array([0., 800.])
    factors = np.ones(2)
    integral = np.array([0., 800.])
    assert constant_crossing(800.) == (800., False)
    assert invert_exposure(800., grid, factors, integral) == (800., False)
    assert constant_crossing(800.01) == (800., True)
    assert invert_exposure(800.01, grid, factors, integral) == (800., True)


def test_zero_exposure_probe_boundary_fallback():
    J = .8
    h = probe_delay(J)
    counts = probe_probabilities(J, .1, 0.) * 10000
    k, w, _, fallback, status = estimate_probe(counts, J, h)
    assert fallback and status == 'zero_exposure'
    assert (k, w) == (.5, h)


def test_forecast_api_excludes_unavailable_truth():
    import inspect
    assert list(inspect.signature(forecast).parameters) == ['coords', 'rates', 'exposure', 'h']
    rates = dimer_rates(.8, .1, .2, .4)
    coords = np.ones(12) * .1
    baseline = forecast(coords, rates, 10., 15.)
    for unavailable_target, future_path in [(1., np.ones(5)), (500., np.arange(5))]:
        assert unavailable_target != baseline[0]
        assert forecast(coords, rates, 10., 15.) == baseline


def test_output_directory_must_be_new(tmp_path):
    from scripts.dimer_shared_clock import run
    marker = tmp_path / 'untouched'
    marker.write_text('safe')
    with pytest.raises(FileExistsError):
        run(tmp_path, pilot=True)
    assert marker.read_text() == 'safe'


def test_validate_rejects_tampering_and_bad_shots():
    from scripts.dimer_shared_clock import array_digest, validate_arrays, JS, DIAGNOSTICS
    from scripts.dimer_shared_clock import ENSEMBLES
    rows = [(152621, j, e, 0) for j in JS for e in range(len(ENSEMBLES))]
    n = len(rows)
    h = np.array([probe_delay(row[1]) for row in rows])
    cases = {'case_id': np.arange(n), 'seed': np.array([r[0] for r in rows]),
             'J': np.array([r[1] for r in rows]), 'ensemble': np.array([r[2] for r in rows]),
             'index': np.zeros(n, int), 'k': np.full(n, .5), 'h': h,
             'lifetime_exposure': np.full(n, 800.), 'exposure_h': np.column_stack((h,h)),
             'crossing': np.full((n, 2), 800.), 'censored': np.zeros((n, 2), bool)}
    cases.update({'diagnostic_'+key: np.zeros((n, 2)) for key in DIAGNOSTICS})
    obs = {'case_id': np.arange(n), 'probe': np.zeros((n,2,1,4), int),
           'five': np.zeros((n,2,1,5,4), int), 'nine': np.zeros((n,2,1,9,4), int)}
    obs['probe'][..., 0] = 2520
    obs['five'][..., 0] = 756
    obs['nine'][..., 0] = 420
    shape = (n,2,1,2,3)
    pred = {'case_id': np.arange(n), 'forecasts': np.zeros(shape),
            'coordinates': np.zeros(shape+(12,)), 'forecast_fallback': np.zeros(shape,bool),
            'probe_estimates': np.ones((n,2,1,3)), 'probe_fallback': np.zeros((n,2,1),bool),
            'probe_status': np.full((n,2,1), 'interior')}
    config = {'seeds': [152621], 'n_per_J_ensemble_seed': 1, 'budgets': [6300]}
    def update_hashes():
        config['array_shapes'] = {name: {k: list(v.shape) for k,v in arr.items()}
                                  for name,arr in [('cases.npz', cases), ('observations.npz',obs), ('forecasts.npz',pred)]}
        config['array_sha256'] = {name: {k: array_digest(v) for k,v in arr.items()}
                                  for name,arr in [('cases.npz', cases), ('observations.npz',obs), ('forecasts.npz',pred)]}
    update_hashes()
    assert validate_arrays(config,cases,obs,pred)['n'] == n
    obs['probe'][0,0,0,0] += 1
    with pytest.raises(ValueError, match='digest mismatch'):
        validate_arrays(config,cases,obs,pred)
    update_hashes()
    with pytest.raises(ValueError, match='shot totals'):
        validate_arrays(config,cases,obs,pred)
    obs['probe'][0,0,0,0] -= 1
    cases['censored'][0,0] = True
    update_hashes()
    with pytest.raises(ValueError, match='censor mismatch'):
        validate_arrays(config,cases,obs,pred)
