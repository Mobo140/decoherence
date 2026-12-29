import time
import numpy as np
import pytest
from scipy.optimize import minimize

from src.evaluation.dimer_window_fit import (Counts, _OFF, _OPS, _chart, _frequency,
    _initial_state, _state, extract_counts, fit_window, model_probabilities,
    objective_and_gradient)
from src.physics.dimer_modes import ENERGY_BASIS, dimer_rates, propagate


def state(seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=4)+1j*rng.normal(size=4)
    return v/np.linalg.norm(v)


def exact_window(v, J, k):
    rho = ENERGY_BASIS @ np.outer(v, v.conj()) @ ENERGY_BASIS.conj().T
    rates = dimer_rates(J, .1, .2, k)
    return np.array([[np.trace(propagate(rho, rates, t) @ op).real for op in _OPS]
                     for t in range(20)])


def probabilities_to_window(joint, parity, shots, rng):
    joint_counts = np.array([[rng.multinomial(shots, p) for p in row] for row in joint])
    parity_counts = np.array([[rng.multinomial(shots, p) for p in row] for row in parity])
    window = np.zeros((20, 15))
    for i in range(3):
        x = joint_counts[:, i]/shots
        window[:, i] = x[:, 0]+x[:, 1]-x[:, 2]-x[:, 3]
        window[:, 3+i] = x[:, 0]-x[:, 1]+x[:, 2]-x[:, 3]
        window[:, 6+4*i] = x[:, 0]-x[:, 1]-x[:, 2]+x[:, 3]
    for z, (i, j) in enumerate(_OFF):
        window[:, 6+3*i+j] = (parity_counts[:, z, 0]-parity_counts[:, z, 1])/shots
    return window.astype(np.float32), joint_counts, parity_counts


def test_forward_and_count_extraction():
    v = state(4)
    params, pivot = _chart(v, 3.2, .5)
    j, p = model_probabilities(params, pivot)
    x = exact_window(v, .8, .5)
    for i in range(3):
        expected = np.stack([(1+s*x[:, i]+t*x[:, 3+i]+s*t*x[:, 6+4*i])/4
                             for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))], axis=-1)
        np.testing.assert_allclose(j[:, i], expected, atol=1e-14)
    for z, (i, l) in enumerate(_OFF):
        np.testing.assert_allclose(p[:, z, 0], (1+x[:, 6+3*i+l])/2, atol=1e-14)
    window, jc, pc = probabilities_to_window(j, p, 1000, np.random.default_rng(42))
    counts = extract_counts(window)
    np.testing.assert_array_equal(counts.joint, jc)
    np.testing.assert_array_equal(counts.parity, pc)
    window[0, 0] += .001
    with pytest.raises(ValueError):
        extract_counts(window)


@pytest.mark.parametrize('k,x', [(0., 2.404825557695773), (.5, .0), (1., 0.)])
def test_forward_against_original_physical_generator(k, x):
    import qutip as qt
    from scipy.linalg import expm
    from scipy.optimize import brentq
    from scipy.special import j0
    from src.physics.kondo_bath import chain_spin_operators, kondo_collapse_operators

    if k == .5:
        x = brentq(lambda value: j0(value)**2-.5, 0, 2.404825557695773)
    J, v = .8, state(12)
    from src.evaluation.dimer_window_fit import _P
    h = qt.Qobj(J*sum(np.kron(p, p) for p in _P), dims=[[2, 2], [2, 2]])
    cops = kondo_collapse_operators(h, chain_spin_operators(2), [0, x],
                                    rho_J=.1, kT=.2, k_F=1, dim=2)
    generator = qt.liouvillian(h, cops).full()
    rho = ENERGY_BASIS @ np.outer(v, v.conj()) @ ENERGY_BASIS.conj().T
    params, pivot = _chart(v, 4*J, k)
    joint, parity = model_probabilities(params, pivot)
    for t in (0, 5, 19):
        actual = (expm(generator*t) @ rho.reshape(-1, order='F')).reshape(4, 4, order='F')
        means = np.array([np.trace(actual @ op).real for op in _OPS])
        for i in range(3):
            expected = [(1+s*means[i]+u*means[3+i]+s*u*means[6+4*i])/4
                        for s, u in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
            np.testing.assert_allclose(joint[t, i], expected, atol=2e-13)
        for z, (i, j) in enumerate(_OFF):
            assert parity[t, z, 0] == pytest.approx((1+means[6+3*i+j])/2, abs=2e-13)


def test_analytic_gradient_against_finite_difference():
    params, pivot = _chart(state(5), 3.2, .5)
    j, p = model_probabilities(params, pivot)
    counts = Counts(1000*j, 1000*p, 1000)
    probe = params + np.array([.04, .03, .02, -.03, .04, .01, -.02, .02])
    _, grad = objective_and_gradient(probe, counts, pivot)
    step = 1e-6
    finite = np.array([(objective_and_gradient(probe+np.eye(8)[i]*step, counts, pivot)[0]
                        - objective_and_gradient(probe-np.eye(8)[i]*step, counts, pivot)[0])/(2*step)
                       for i in range(8)])
    np.testing.assert_allclose(grad, finite, atol=2e-8, rtol=2e-5)


@pytest.mark.parametrize('J,k,seed', [(.4, .25, 4), (.8, .5, 5), (1.2, .75, 6)])
def test_noiseless_initialization_and_fit(J, k, seed):
    v = state(seed)
    x = exact_window(v, J, k)
    gap, _ = _frequency(x)
    initial, pivot = _chart(_initial_state(x, gap), gap, .5)
    truth, truth_pivot = _chart(v, 4*J, k)
    j, p = model_probabilities(truth, truth_pivot)
    counts = Counts(1000*j, 1000*p, 1000)
    result = minimize(objective_and_gradient, initial, args=(counts, pivot), jac=True,
                      method='L-BFGS-B', bounds=[(1.6, 4.8), (0, 1)]+[(None, None)]*6,
                      options={'maxiter': 250, 'ftol': 1e-13, 'gtol': 1e-8})
    assert result.success
    np.testing.assert_allclose(result.x[:2], [4*J, k], atol=2e-3)
    fitted = _state(result.x, pivot)
    assert abs(np.vdot(v, fitted)) > .99999


def test_failure_and_no_future_access():
    fit = fit_window(np.zeros((20, 15)))
    assert not fit.success and fit.status == 'unidentifiable_gap_signal'
    assert np.isnan(fit.threshold)
    with pytest.raises(ValueError):
        fit_window(np.zeros((21, 15)))
    with pytest.raises(ValueError):
        extract_counts(np.full((20, 15), np.nan))


def test_synthetic_prefix_acquisition_counts():
    from src.evaluation.dimer_prefix import generate_case

    case = generate_case(4721, 0)
    extracted = extract_counts(case.window)
    np.testing.assert_array_equal(extracted.joint, case.counts[:, [0, 4, 8], :])
    for z, (i, j) in enumerate(_OFF):
        raw = case.counts[:, 3*i+j]
        np.testing.assert_array_equal(extracted.parity[:, z, 0], raw[:, 0]+raw[:, 3])
        np.testing.assert_array_equal(extracted.parity[:, z, 1], raw[:, 1]+raw[:, 2])


def test_public_parameter_and_counts_validation():
    params, pivot = _chart(state(4), 3.2, .5)
    for invalid in (params[:7], np.full(8, np.nan), np.r_[5., params[1:]],
                    np.r_[params[0], -1., params[2:]]):
        with pytest.raises(ValueError):
            model_probabilities(invalid, pivot)
    with pytest.raises(ValueError):
        model_probabilities(params, 4)
    with pytest.raises(ValueError):
        objective_and_gradient(params, Counts(np.zeros((20, 3, 4)),
                                              np.zeros((20, 6, 2)), 1000), pivot)


def test_optimizer_nonfinite_and_retry_iteration_accounting(monkeypatch):
    from types import SimpleNamespace
    import src.evaluation.dimer_window_fit as module

    params, pivot = _chart(state(8), 3.2, .5)
    j, p = model_probabilities(params, pivot)
    window, _, _ = probabilities_to_window(j, p, 1000, np.random.default_rng(42))
    monkeypatch.setattr(module, 'minimize', lambda *args, **kwargs:
                        SimpleNamespace(nit=2, x=np.full(8, np.nan), fun=np.nan, success=False))
    failed = fit_window(window)
    assert not failed.success and failed.status == 'optimizer_nonfinite'
    assert np.isnan(failed.threshold) and failed.iterations == 2
    calls = []
    def fake_minimize(fun, start, **kwargs):
        calls.append(True)
        return SimpleNamespace(nit=3 if len(calls) == 1 else 4, x=start,
                               fun=1., success=len(calls) > 1, message='test')
    monkeypatch.setattr(module, 'minimize', fake_minimize)
    fit = fit_window(window)
    assert fit.iterations == 7 and fit.retries == 1


def test_synthetic_fits_and_timing():
    rng = np.random.default_rng(789)
    elapsed = []
    for seed, J, k in zip(range(5), (.4, .6, .8, 1., 1.2), (.15, .3, .5, .7, .85)):
        params, pivot = _chart(state(seed), 4*J, k)
        j, p = model_probabilities(params, pivot)
        window, _, _ = probabilities_to_window(j, p, 1000, rng)
        start = time.perf_counter()
        fit = fit_window(window)
        elapsed.append(time.perf_counter()-start)
        assert fit.success, fit.status
        assert np.isfinite(fit.threshold) and fit.threshold > 0
        assert abs(fit.J-J) < .02
        assert abs(fit.k-k) < .2
    print('synthetic fit durations (s):', elapsed)
