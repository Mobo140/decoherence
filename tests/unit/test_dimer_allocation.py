import time
import numpy as np
import pytest
from scipy.optimize import approx_fprime

from src.evaluation.dimer_allocation import (choose_allocation, prior_allocation,
    threshold_gradient, _fishers, _round_total, _uniform_pilot)
from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time


def random_state(seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4))
    rho = z @ z.conj().T
    return rho/np.trace(rho)


def coords(rho):
    return coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)


@pytest.mark.parametrize('k', [0., .5, 1.])
@pytest.mark.parametrize('seed', [1, 4, 8])
def test_implicit_threshold_gradient_against_finite_difference(k, seed):
    rates = dimer_rates(.8, .1, .2, k)
    c = coords(random_state(seed))
    gradient = threshold_gradient(c, rates)
    step = 1e-6
    finite = np.array([(float(threshold_time(c+np.eye(12)[i]*step, rates))
                        - float(threshold_time(c-np.eye(12)[i]*step, rates)))/(2*step)
                       for i in range(12)])
    np.testing.assert_allclose(gradient, finite, atol=1e-5, rtol=2e-6)


@pytest.mark.parametrize('name', ['seven', 'nine'])
@pytest.mark.parametrize('budget', [6300, 63000])
def test_adaptive_allocation_uses_valid_pilot_and_exact_budget(name, budget):
    rates = dimer_rates(.8, .1, .2, .5)
    model = build_measurement_map(rates, protocol_cells(name))
    pilot = _uniform_pilot(budget, len(model.cells))
    rho = random_state(2)
    counts = model.sample_counts(rho, int(pilot[0]), np.random.default_rng(42))
    result = choose_allocation(model, rates, counts, budget)
    assert result.status == 'optimized'
    assert sum(result.total_counts) == budget
    assert np.all(result.total_counts >= pilot)
    assert np.isclose(result.fractions.sum(), 1)
    assert np.min(result.fractions) >= .2/len(pilot)-1e-9
    assert result.objective <= 1+1e-7


def test_prior_batched_and_bad_pilot_fallback():
    rates = dimer_rates(.8, .1, .2, .5)
    model = build_measurement_map(rates, protocol_cells('seven'))
    states = np.array([random_state(i) for i in range(6)])
    start = time.perf_counter()
    result = prior_allocation(model, rates, states, 6300)
    elapsed = time.perf_counter()-start
    print('six-state prior allocation seconds:', elapsed)
    assert result.status == 'optimized' and result.objective <= 1+1e-7
    assert result.total_counts.sum() == 6300
    pilot = np.full((7, 4), 45.)
    zero = choose_allocation(model, rates, pilot, 6300)
    assert zero.status.startswith('uniform_fallback')
    assert zero.total_counts.sum() == 6300
    pilot[0, 0] = np.nan
    invalid = choose_allocation(model, rates, pilot, 6300)
    assert invalid.status == 'uniform_fallback: nonfinite pilot'
    with pytest.raises(ValueError):
        choose_allocation(model, rates, np.zeros((7, 4)), 6300)


def test_optimizer_derivative_and_no_worse_than_uniform(monkeypatch):
    import src.evaluation.dimer_allocation as module
    rates = dimer_rates(.8, .1, .2, .5)
    model = build_measurement_map(rates, protocol_cells('nine'))
    rho = random_state(10)
    real_minimize = module.minimize
    checked = []
    def inspect(fun, x, **kwargs):
        value, gradient = fun(x)
        numerical = approx_fprime(x, lambda v: fun(v)[0], 1e-7)
        np.testing.assert_allclose(gradient, numerical, atol=2e-5, rtol=2e-5)
        checked.append(value)
        return real_minimize(fun, x, **kwargs)
    monkeypatch.setattr(module, 'minimize', inspect)
    result = prior_allocation(model, rates, rho[None], 6300)
    assert checked == pytest.approx([1.])
    assert result.status == 'optimized' and result.objective <= 1


def test_rounding_and_invalid_design():
    pilot = _uniform_pilot(6301, 7)
    total = _round_total(np.array([.6, .1, .08, .07, .06, .05, .04]), pilot, 6301)
    assert total.sum() == 6301 and np.all(total >= pilot)
    np.testing.assert_array_equal(total, _round_total(np.array([.6, .1, .08, .07, .06, .05, .04]), pilot, 6301))
    with pytest.raises(ValueError):
        threshold_gradient(np.zeros(12), dimer_rates(.8, .1, .2, .5))
    one_mode = np.zeros(12); one_mode[0] = .2
    assert np.isfinite(threshold_gradient(one_mode, dimer_rates(.8, .1, .2, 1))).all()
    model = build_measurement_map(dimer_rates(.8, .1, .2, .5), protocol_cells('five'))
    with pytest.raises(ValueError):
        prior_allocation(model, dimer_rates(.8, .1, .2, .5), random_state(1)[None], 6300)
