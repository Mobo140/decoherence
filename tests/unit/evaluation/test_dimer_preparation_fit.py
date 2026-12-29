import inspect

import numpy as np
import pytest
import qutip as qt
import torch
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import j0, jn_zeros

from src.evaluation import dimer_preparation_fit as fit
from src.evaluation import dimer_window_fit as original
from src.evaluation.dimer_prefix import measure_prefix
from src.physics.dimer_modes import ENERGY_BASIS
from src.physics.kondo_bath import chain_spin_operators, kondo_collapse_operators


def dense_generator(J, k):
    root = jn_zeros(0, 1)[0]
    x = 0. if k == 1 else root if k == 0 else brentq(lambda z: j0(z)**2-k, 0, root)
    pauli = original._P
    ham = qt.Qobj(J*sum(np.kron(s, s) for s in pauli), dims=[[2, 2], [2, 2]])
    cops = kondo_collapse_operators(ham, chain_spin_operators(2), [0., x],
                                    rho_J=.1, kT=.2, k_F=1, dim=2)
    return qt.liouvillian(ham, cops).full()


def density_series(params, pivot, impurity, k):
    v = original._state(params, pivot)
    energy_rho = (1-impurity)*np.outer(v, v.conj()) + impurity*np.eye(4)/4
    rho = ENERGY_BASIS @ energy_rho @ ENERGY_BASIS.conj().T
    L = dense_generator(params[0]/4, k)
    vec = rho.reshape(16, order='F')
    return np.array([(expm(L*t) @ vec).reshape(4, 4, order='F') for t in range(20)])


def direct_probabilities(states):
    means = np.real(np.einsum('tij,kji->tk', states, original._OPS))
    corr = means[:, 6:].reshape(20, 3, 3)
    joint = np.stack([np.stack([(1+s*means[:, i]+t*means[:, 3+i]+s*t*corr[:, i, i])/4
                                for s, t in ((1, 1), (1, -1), (-1, 1), (-1, -1))], axis=-1)
                      for i in range(3)], axis=1)
    parity = np.stack([np.stack(((1+corr[:, i, j])/2, (1-corr[:, i, j])/2), axis=-1)
                       for i, j in original._OFF], axis=1)
    return joint, parity


@pytest.mark.parametrize('k', [0., .5, 1.])
@pytest.mark.parametrize('impurity', [0., .1])
def test_dense_qutip_thermal_evolution_and_outcome_order(k, impurity):
    params = np.array([3.2, k, .3, -.4, .2, .5, -.2, .1])
    states = density_series(params, 0, impurity, k)
    expected_joint, expected_parity = direct_probabilities(states)
    joint, parity = fit.model_probabilities(np.r_[params, impurity], 0)
    np.testing.assert_allclose(joint, expected_joint, atol=2e-13, rtol=0)
    np.testing.assert_allclose(parity, expected_parity, atol=2e-13, rtol=0)
    np.testing.assert_allclose(joint.sum(axis=-1), 1., atol=1e-14, rtol=0)
    np.testing.assert_allclose(parity.sum(axis=-1), 1., atol=1e-14, rtol=0)


def test_mixed_identity_is_nonunital_except_k_one():
    params = np.array([3.2, .5, .3, -.4, .2, .5, -.2, .1])
    input9 = torch.tensor(np.r_[params, .1], dtype=torch.float64)
    actual = fit._torch_preparation_means(input9, 0).detach().numpy()
    pure = original._torch_means(input9[:8], 0).detach().numpy()
    # The evolved identity contributes a nonzero diagonal correlator.
    assert np.max(abs(actual[1:, 6] - .9*pure[1:, 6])) > 1e-5
    input9[1] = 1.
    actual = fit._torch_preparation_means(input9, 0).detach().numpy()
    pure = original._torch_means(input9[:8], 0).detach().numpy()
    np.testing.assert_allclose(actual, .9*pure, atol=1e-14, rtol=0)


def test_zero_impurity_matches_original_likelihood_and_gradient():
    params = np.array([3.2, .5, .3, -.4, .2, .5, -.2, .1])
    counts = original.Counts(np.full((20, 3, 4), 250), np.full((20, 6, 2), 500), 1000)
    a, ga = original.objective_and_gradient(params, counts, 0)
    b, gb = fit.objective_and_gradient(np.r_[params, 0.], counts, 0)
    assert b == pytest.approx(a, abs=1e-15)
    np.testing.assert_allclose(gb[:8], ga, atol=1e-13, rtol=0)
    joint_old, parity_old = original.model_probabilities(params, 0)
    joint_new, parity_new = fit.model_probabilities(np.r_[params, 0.], 0)
    np.testing.assert_allclose(joint_old, joint_new, atol=1e-15, rtol=0)
    np.testing.assert_allclose(parity_old, parity_new, atol=1e-15, rtol=0)


def test_nine_parameter_gradient_matches_finite_differences():
    params = np.array([3.2, .5, .3, -.4, .2, .5, -.2, .1, .1])
    counts = original.Counts(np.full((20, 3, 4), 250), np.full((20, 6, 2), 500), 1000)
    _, gradient = fit.objective_and_gradient(params, counts, 0)
    approx = []
    for i in range(9):
        step = np.zeros(9)
        step[i] = 1e-6
        a = fit.objective_and_gradient(params+step, counts, 0)[0]
        b = fit.objective_and_gradient(params-step, counts, 0)[0]
        approx.append((a-b)/2e-6)
    np.testing.assert_allclose(gradient, approx, atol=2e-8, rtol=0)


def test_fit_interface_failure_and_nuisance_validity():
    assert list(inspect.signature(fit.fit_window).parameters) == ['window', 'shots']
    zero = np.zeros((20, 15), dtype=np.float32)
    failed = fit.fit_window(zero)
    assert not failed.success and failed.status == 'unidentifiable_gap_signal'
    assert np.isnan(failed.threshold) and np.isnan(failed.impurity)
    params = np.array([3.2, .5, .3, -.4, .2, .5, -.2, .1])
    states = density_series(params, 0, .1, .5)
    _, window = measure_prefix(states, np.random.default_rng(42))
    result = fit.fit_window(window)
    assert isinstance(result, fit.DimerPreparationFit)
    assert result.success and result.status == 'converged'
    assert result.impurity == pytest.approx(.1, abs=.03)
    assert result.J == pytest.approx(.8, abs=.01)
    assert 0 <= result.k <= 1 and np.isfinite(result.threshold) and result.threshold > 0
    assert np.linalg.norm(result.initial_state_energy) == pytest.approx(1.)
    with pytest.raises(ValueError):
        fit.fit_window(np.zeros((21, 15)))


def test_initial_impurity_and_single_retry(monkeypatch):
    from types import SimpleNamespace
    params = np.array([3.2, .5, .3, -.4, .2, .5, -.2, .1])
    states = density_series(params, 0, .1, .5)
    _, window = measure_prefix(states, np.random.default_rng(42))
    calls = []
    def unsuccessful(objective, x, **kwargs):
        calls.append(np.array(x))
        return SimpleNamespace(x=np.array(x), fun=1., nit=2, success=False, message='stopped')
    monkeypatch.setattr(fit, 'minimize', unsuccessful)
    result = fit.fit_window(window)
    assert len(calls) == 2 and calls[0][-1] == pytest.approx(.05)
    assert result.retries == 1 and result.iterations == 4
    assert not result.success and result.status.startswith('optimizer_failure')
