import numpy as np
import pytest

from src.blocks import observe, target
from src.blocks.evolve import States
from src.data.kondo_physics_features import PAULI_NAMES
from src.evaluation.dimer_prefix import (HORIZON, OU_STEP, PREFIX_TIMES, SHOTS, _stream,
    compute_labels, draw_initial_state, draw_innovations, draw_parameters, exposure_path,
    generate_case, grid_crossing, measure_prefix, prefix_states, window_from_counts)
from src.physics.dimer_modes import ENERGY_BASIS, dimer_rates


def test_counts_match_existing_finite_shots_on_exact_prefix(monkeypatch):
    seed, index = 4721, 0
    params = draw_parameters(seed, index)
    rho = draw_initial_state(seed, index)
    rates = dimer_rates(params.J, .1, .2, params.k)
    grid, factor, integral = exposure_path(draw_innovations(seed, index), params.s, params.tau)
    states = prefix_states(rho, rates, grid, factor, integral)
    counts, window = measure_prefix(states, _stream(seed, index, 3))
    recorded = []
    original_draw = observe._draw_counts
    def capture(rng, n_shots, probabilities):
        drawn = original_draw(rng, n_shots, probabilities)
        recorded.append(drawn)
        return drawn
    monkeypatch.setattr(observe, '_draw_counts', capture)
    reference = observe.finite_shots(States(PREFIX_TIMES, list(states)), SHOTS, 'tomography',
                                     _stream(seed, index, 3), reconstruct=False)
    expected = np.column_stack([reference.series[name] for name in PAULI_NAMES]).astype(np.float32)
    np.testing.assert_array_equal(window, expected)
    np.testing.assert_array_equal(counts, np.stack(recorded, axis=1))
    np.testing.assert_array_equal(counts.sum(axis=-1), np.full((20, 9), SHOTS))
    assert counts.shape == (20, 9, 4) and counts.dtype == np.int64
    assert window.shape == (20, 15) and window.dtype == np.float32
    np.testing.assert_array_equal(window, window_from_counts(counts))


def test_future_change_strictly_after_t19_preserves_all_measurements():
    seed, index = 4731, 0
    noise = draw_innovations(seed, index)
    altered = noise.copy()
    altered[round(19 / OU_STEP) + 1:] += 2.0
    first = generate_case(seed, index, innovations=noise)
    second = generate_case(seed, index, innovations=altered)
    assert first.parameters == second.parameters
    np.testing.assert_array_equal(first.counts, second.counts)
    np.testing.assert_array_equal(first.window, second.window)
    assert first.labels.continuous_defined and second.labels.continuous_defined
    assert first.labels.continuous != pytest.approx(second.labels.continuous)
    assert first.labels.grid != pytest.approx(second.labels.grid)
    assert not hasattr(first, 'states') and not hasattr(first, 'ou_path')


def test_grid_strict_crossing_matches_legacy_including_endpoint_and_early():
    values = np.linspace(2., .1, 801)
    assert grid_crossing(values)[:2] == target.first_crossing(np.arange(801), values, values[0]/np.e)
    endpoint = np.full(801, 1.)
    endpoint[-1] = 1/np.e
    assert grid_crossing(endpoint)[:2] == (HORIZON, True)
    early = np.linspace(1., .01, 801)
    early[1:] = .01
    result, censored, _ = grid_crossing(early)
    assert not censored and 0 < result < 1
    assert result == target.first_crossing(np.arange(801), early, 1/np.e)[0]


def test_nearly_null_and_zero_coherence_are_preserved():
    grid, factor, integral = exposure_path(np.zeros(round(HORIZON / OU_STEP)+1), .1, 1.)
    rates = dimer_rates(.8, .1, .2, .4)
    energy = np.eye(4, dtype=complex)/4
    energy[0, 1] = energy[1, 0] = 1e-13
    rho = ENERGY_BASIS @ energy @ ENERGY_BASIS.conj().T
    labels = compute_labels(rho, rates, grid, factor, integral)
    assert labels.low_initial_coherence and labels.grid == 0
    assert labels.continuous_defined and np.isfinite(labels.continuous)
    zero = compute_labels(np.eye(4)/4, rates, grid, factor, integral)
    assert zero.low_initial_coherence and zero.grid == 0
    assert not zero.continuous_defined and np.isnan(zero.continuous)


def test_keyed_repeat_and_parameter_ranges():
    a = generate_case(4732, 0)
    b = generate_case(4732, 0)
    c = generate_case(4732, 1)
    np.testing.assert_array_equal(a.counts, b.counts)
    np.testing.assert_array_equal(a.window, b.window)
    assert a.parameters == b.parameters and a.parameters != c.parameters
    p = a.parameters
    assert .4 <= p.J <= 1.2 and 0 <= p.x <= 2*np.pi
    assert 0 <= p.s <= .3 and .5 <= p.tau <= 2 and 0 <= p.k <= 1
    assert PREFIX_TIMES.tolist() == list(range(20))
    assert len(PAULI_NAMES) == 15


def test_invalid_counts_are_rejected():
    with pytest.raises(ValueError):
        window_from_counts(np.zeros((20, 9, 4), dtype=int))


@pytest.mark.parametrize('bad', [
    np.diag([1.2, -.2, 0., 0.]),
    np.eye(4) / 5,
    np.array([[.25, .1, 0, 0], [0, .25, 0, 0], [0, 0, .25, 0], [0, 0, 0, .25]]),
])
def test_invalid_density_is_rejected(bad):
    states = np.broadcast_to(bad, (20, 4, 4))
    with pytest.raises(ValueError, match='density matrices'):
        measure_prefix(states, np.random.default_rng(1))


def test_grid_stream_and_overflow_validation(monkeypatch):
    from src.evaluation import dimer_prefix as prefix
    assert not PREFIX_TIMES.flags.writeable
    with pytest.raises(ValueError):
        draw_parameters(2, 1.5)
    with pytest.raises(ValueError, match='OU path'):
        exposure_path(np.ones(round(HORIZON / OU_STEP) + 1), 1e4, 1.)
    monkeypatch.setattr(prefix, 'OU_STEP', 0.)
    with pytest.raises(ValueError, match='OU step'):
        exposure_path(np.ones(2), .1, 1.)
