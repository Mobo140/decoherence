import numpy as np
import pytest
import qutip as qt
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import j0, jn_zeros

from src.evaluation.dimer_preparation_readout import (estimate_depolarized,
    estimate_known_depolarization, four_setting_cells)
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, coherence_decay, dimer_rates, threshold_time
from src.physics.kondo_bath import chain_spin_operators, kondo_collapse_operators

P = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def probabilities(rho, cells):
    p = []
    for a, b, _ in cells:
        x, y = np.einsum('i,ijk->jk', a, P), np.einsum('i,ijk->jk', b, P)
        q = [np.trace(rho @ np.kron((np.eye(2)+s*x)/2, (np.eye(2)+t*y)/2)).real
             for s in (1, -1) for t in (1, -1)]
        q = np.clip(q, 0, None); p.append(q/np.sum(q))
    return np.array(p)


def energy_coords(rho):
    return coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)


def haar(seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=4)+1j*rng.normal(size=4)
    return v/np.linalg.norm(v)


def state(v, e):
    return (1-e)*np.outer(v, v.conj())+e*np.eye(4)/4


@pytest.mark.parametrize('e', [0., .1, .5])
def test_exact_haar_recovery_and_batched_oracle(e):
    cells = four_setting_cells()
    rhos = np.array([state(haar(i), e) for i in range(30)])
    counts = np.array([10000*probabilities(rho, cells) for rho in rhos])
    estimates = estimate_depolarized(counts)
    oracle = estimate_known_depolarization(counts[..., :3, :], np.full(30, e))
    np.testing.assert_allclose(estimates.e_raw, e, atol=1e-13)
    np.testing.assert_allclose(estimates.e_hat, e, atol=1e-13)
    np.testing.assert_allclose(estimates.pure_populations.sum(axis=-1), 1.)
    np.testing.assert_allclose(oracle.coords, estimates.coords, atol=3e-13)
    for rho, estimated in zip(rhos, estimates.coords):
        actual = energy_coords(rho)
        for k in (0., .5, 1.):
            rates = dimer_rates(.8, .1, .2, k)
            for t in (0., 1., 20., 200.):
                assert coherence_decay(estimated, rates, t)*(1-e) == pytest.approx(
                    coherence_decay(actual, rates, t), abs=3e-13)
            assert float(threshold_time(estimated, rates)) == pytest.approx(float(threshold_time(actual, rates)), abs=1e-10)


def test_energy_basis_edges_zero_populations_and_vanishing_magnetization():
    cells = four_setting_cells()
    energy_vectors = [np.array([0, 1, 0, 0]), np.array([1, 0, 0, 0]),
                      np.array([0, 0, 1, 0]), np.array([1, 0, 0, 1])/np.sqrt(2)]
    for e in (0., .1, .5):
        for vector in energy_vectors:
            rho = state(ENERGY_BASIS @ vector, e)
            model = estimate_depolarized(probabilities(rho, cells)*1000)
            assert np.isfinite(model.coords).all() and np.isfinite(model.pure_populations).all()
            assert model.e_hat == pytest.approx(e, abs=1e-12)
            assert np.all(model.pure_populations >= 0)
            assert model.pure_populations.sum() == pytest.approx(1)


def test_shot_noise_projection_bounds_and_invalid_counts():
    rng = np.random.default_rng(42)
    rho = state(haar(15), .3)
    p = probabilities(rho, four_setting_cells())
    counts = np.array([rng.multinomial(30, row) for row in p])
    result = estimate_depolarized(counts)
    assert 0 <= result.e_hat <= .5 and np.isfinite(result.coords).all()
    assert np.all(result.pure_populations >= 0) and result.pure_populations.sum() == pytest.approx(1)
    for bad in (np.zeros((4, 4)), np.full((4, 4), np.nan), -np.ones((4, 4)),
                np.ones((3, 4)), np.full((4, 4), 1e308)):
        with pytest.raises(ValueError):
            estimate_depolarized(bad)
    with pytest.raises(ValueError):
        estimate_known_depolarization(np.ones((3, 4)), .51)
    with pytest.raises(ValueError):
        estimate_known_depolarization(np.ones((2, 3, 4)), np.ones(3))


def test_three_setting_ambiguity_fourth_disambiguates():
    direction = np.ones(3)/np.sqrt(3)
    operator = np.einsum('i,ijk->jk', direction, P)
    singlet = ENERGY_BASIS[:, 0]
    def rotated(theta):
        local = np.cos(theta/2)*np.eye(2)-1j*np.sin(theta/2)*operator
        return np.kron(local, np.eye(2)) @ singlet
    first = state(rotated(np.pi), .1)
    second = state(rotated(np.arccos(-.95)), 0.)
    p, q = probabilities(first, four_setting_cells()), probabilities(second, four_setting_cells())
    np.testing.assert_allclose(p[:3], q[:3], atol=2e-15)
    assert np.max(abs(p[3]-q[3])) > .01
    result_a, result_b = estimate_depolarized(p), estimate_depolarized(q)
    assert result_a.e_hat == pytest.approx(.1, abs=1e-12)
    assert result_b.e_hat == pytest.approx(0., abs=1e-12)
    rates = dimer_rates(.8, .1, .2, .5)
    ta = float(threshold_time(energy_coords(first), rates))
    tb = float(threshold_time(energy_coords(second), rates))
    assert abs(ta-tb) > 1.
    assert float(threshold_time(result_a.coords, rates)) == pytest.approx(ta, abs=1e-10)
    assert float(threshold_time(result_b.coords, rates)) == pytest.approx(tb, abs=1e-10)


def test_against_dense_original_liouvillian():
    J, k = .8, .5
    h = qt.Qobj(J*sum(np.kron(p, p) for p in P), dims=[[2, 2], [2, 2]])
    root = float(jn_zeros(0, 1)[0])
    x = brentq(lambda z: j0(z)**2-k, 0, root)
    collapse = kondo_collapse_operators(h, chain_spin_operators(2), [0, x], rho_J=.1, kT=.2, k_F=1, dim=2)
    L = qt.liouvillian(h, collapse).full()
    rho = state(haar(313), .3)
    output = estimate_depolarized(probabilities(rho, four_setting_cells()))
    rates = dimer_rates(J, .1, .2, k)
    for t in (0, 2, 30, 100):
        actual = (expm(L*t) @ rho.reshape(-1, order='F')).reshape(4, 4, order='F')
        energy = ENERGY_BASIS.conj().T @ actual @ ENERGY_BASIS
        dense = 2*np.sum(abs(energy[np.triu_indices(4, 1)]))
        assert (1-output.e_hat)*coherence_decay(output.coords, rates, t) == pytest.approx(dense, abs=1e-13)
