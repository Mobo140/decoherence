import numpy as np
import pytest

from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, propagate


@pytest.fixture
def rates():
    return dimer_rates(.7, .1, .8, .2)


def mixed_state(seed=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def test_forward_map_matches_independent_projectors_and_dynamics(rates):
    rho = mixed_state()
    model = build_measurement_map(rates, protocol_cells('five'))
    paulis = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    direct = []
    for a, b, t in model.cells:
        aop, bop = np.einsum('i,ijk->jk', a, paulis), np.einsum('i,ijk->jk', b, paulis)
        state = propagate(rho, rates, t)
        direct.append([np.trace(np.kron((np.eye(2)+s*aop)/2, (np.eye(2)+u*bop)/2) @ state).real for s in (1, -1) for u in (1, -1)])
    np.testing.assert_allclose(model.probabilities(rho), direct, atol=1e-14)
    np.testing.assert_allclose(model.probabilities(rho).sum(axis=-1), 1)


@pytest.mark.parametrize('name,rank,identifiable', [('five', 13, True), ('seven', 13, True), ('nine', 15, True), ('parallel', 12, False), ('six', 14, True)])
def test_design_diagnostics_and_exact_inversion(rates, name, rank, identifiable):
    model = build_measurement_map(rates, protocol_cells(name))
    assert model.rank == rank
    assert model.null_dimension == 15-rank
    assert model.identifiable == identifiable
    if not identifiable:
        assert model.offdiag_residual > .1
        with pytest.raises(ValueError, match='does not identify'):
            model.estimate(np.ones((len(model.cells), 4)))
        return
    assert model.offdiag_residual < 1e-10
    assert np.isfinite(model.condition)
    rho = mixed_state()
    expected = coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)
    exact_counts = 10000 * model.probabilities(rho)
    for method in ('linear', 'gls'):
        np.testing.assert_allclose(model.estimate(exact_counts, method), expected, atol=1e-13)
    np.testing.assert_allclose(model._inverse[:12] @ model.matrix.reshape(-1, 15), np.eye(15)[:12], atol=1e-13)


def test_alias_and_zero_delay_are_not_identifying(rates):
    for delay in (0., np.pi / rates.gap):
        model = build_measurement_map(rates, protocol_cells('five', delay))
        assert not model.identifiable
        assert model.offdiag_residual > .1
        with pytest.raises(ValueError, match='does not identify'):
            model.estimate(np.ones((5, 4)))


def test_counts_batch_and_estimation(rates):
    model = build_measurement_map(rates, protocol_cells('five'))
    rho = mixed_state()
    states = np.broadcast_to(rho, (3000, 4, 4))
    rng = np.random.default_rng(42)
    counts = model.sample_counts(states, 400, rng)
    assert counts.shape == (3000, 5, 4)
    np.testing.assert_array_equal(counts.sum(axis=-1), 400)
    # Separate cell ensembles yield no systematic cross-cell correlation.
    assert abs(np.corrcoef(counts[:, 1, 0], counts[:, 4, 0])[0, 1]) < .08
    expected = coherence_coordinates(ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS)
    estimates = model.estimate(counts)
    np.testing.assert_allclose(estimates.mean(axis=0), expected, atol=.005)
    assert model.estimate(counts[:2], method='gls').shape == (2, 12)


def test_energy_diagonal_mixed_state_has_zero_coherence(rates):
    populations = np.diag([.1, .2, .3, .4])
    rho = ENERGY_BASIS @ populations @ ENERGY_BASIS.conj().T
    model = build_measurement_map(rates, protocol_cells('five'))
    np.testing.assert_allclose(model.estimate(10000 * model.probabilities(rho)), 0, atol=1e-14)


def test_validation(rates):
    with pytest.raises(ValueError):
        protocol_cells('five', -1)
    with pytest.raises(ValueError):
        build_measurement_map(rates, [([2, 0, 0], [0, 1, 0], 0)])
    model = build_measurement_map(rates, protocol_cells('nine'))
    with pytest.raises(ValueError):
        model.estimate(np.zeros((9, 4)))


def test_pure_three_cell_decay_matches_haar_states(rates):
    from src.evaluation.dimer_measurements import pure_coordinates
    from src.physics.dimer_modes import coherence_decay, threshold_time

    rng = np.random.default_rng(128)
    vectors = rng.normal(size=(80, 4)) + 1j * rng.normal(size=(80, 4))
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    states = np.einsum('bi,bj->bij', vectors, vectors.conj())
    model = build_measurement_map(rates, protocol_cells('three'))
    estimated = pure_coordinates(model.probabilities(states) * 10000)
    exact = coherence_coordinates(ENERGY_BASIS.conj().T @ states @ ENERGY_BASIS)
    for t in (0, .1, 1, 5, 50):
        np.testing.assert_allclose(coherence_decay(estimated, rates, t),
                                   coherence_decay(exact, rates, t), atol=2e-14)
    np.testing.assert_allclose(threshold_time(estimated, rates),
                               threshold_time(exact, rates), atol=2e-12)


def test_pure_estimator_boundaries_and_mixed_state_limitation(rates):
    from src.evaluation.dimer_measurements import pure_coordinates
    from src.physics.dimer_modes import coherence_decay

    model = build_measurement_map(rates, protocol_cells('three'))
    for column in ENERGY_BASIS.T:
        rho = np.outer(column, column.conj())
        assert np.all(np.isfinite(pure_coordinates(model.probabilities(rho) * 100)))
    noisy = np.array([[10, 0, 0, 0], [10, 0, 0, 0], [0, 10, 0, 0]])
    assert np.all(np.isfinite(pure_coordinates(noisy)))
    mixed = np.eye(4) / 4
    shortcut = pure_coordinates(model.probabilities(mixed) * 100)
    assert coherence_decay(shortcut, rates, 0) > 0
    assert coherence_decay(np.zeros(12), rates, 0) == 0
    with pytest.raises(ValueError):
        pure_coordinates(np.zeros((3, 4)))


def test_invalid_states_and_nonunit_axis_are_rejected(rates):
    model = build_measurement_map(rates, protocol_cells('three'))
    for rho in (np.eye(4), np.diag([1.1, -.1, 0, 0]),
                np.array([[.25, 1, 0, 0], [0, .25, 0, 0],
                          [0, 0, .25, 0], [0, 0, 0, .25]]),
                np.full((4, 4), np.nan)):
        with pytest.raises(ValueError):
            model.probabilities(rho)
    with pytest.raises(ValueError):
        build_measurement_map(rates, [([1.000001, 0, 0], [0, 1, 0], 0)])
