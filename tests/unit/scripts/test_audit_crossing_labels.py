import dataclasses
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j0

from scripts.audit_crossing_labels import (bernstein_integral, integral_at, invert_exposure,
    kondo_one, ou_path, single_initial, single_one)
from src.blocks import channels, legacy, runner
from src.blocks.cli import load_recipe
from src.data.scenarios import build_configs
from src.physics.dimer_modes import dimer_rates, propagate
from src.physics.lindblad_systems import bernstein_gamma


def test_ou_recurrence_and_integral_inversion():
    seed, index, s, tau = 133, 4, .27, .73
    grid, factor, integral = ou_path(seed, index, s, tau, t_max=3.)
    base = channels.Channel(np.eye(2), 1.)
    actual = channels.ou_modulation([base], s, tau, 3., runner._streams(seed, index)['channels'])[0]
    for t in (0., .125, 1.31, 2.999, 3.):
        assert factor[round(t/.01)] == pytest.approx(actual.rate(grid[round(t/.01)]), abs=1e-14)
        exposure = float(integral_at(t, grid, factor, integral))
        recovered, censored = invert_exposure(exposure, grid, factor, integral)
        if t < 3:
            assert not censored
            assert recovered == pytest.approx(t, abs=1e-13)
        else:
            assert recovered == pytest.approx(3., abs=1e-13)


def test_bernstein_antiderivative():
    coeffs = [.1, .6, .3, .4, .2]
    for t in (0, 1.1, 15, 20):
        expected = quad(lambda x: bernstein_gamma(x, np.array(coeffs), 20), 0, t)[0]
        assert bernstein_integral(coeffs, 20, t) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize('scenario', ['A', 'B', 'C'])
def test_single_qubit_replay_against_runner(scenario):
    seed, n, index = 20261370, 10, 0
    sid = 'ABC'.index(scenario)
    config = build_configs(n, seed)[scenario][index]
    physical_seed = int(np.random.SeedSequence(seed, spawn_key=(sid, index, 0)).generate_state(1)[0])
    recipe = dataclasses.replace(legacy.recipe_for(config), seeds='spawn')
    run = runner.run(recipe, 1, physical_seed, keep_states=True, cache_dir=None)[0]
    grid, _, censored, _ = single_one(config, scenario, single_initial(seed, sid, index))
    assert censored == run.target.censored
    # Independent analytic solution compared with numerical ODE integration.
    assert grid == pytest.approx(run.target.time, abs=.003)


@pytest.mark.parametrize("index", [2, 7, 9])
def test_kondo_short_path_against_runner(index):
    seed, n = 20261353, 10
    recipe = load_recipe(Path('scripts/recipes/kondo_two_qubit.json'))
    params = runner.sample_params(recipe, n, seed)[index]
    recipe = dataclasses.replace(recipe, t_max=5.)
    run = runner.run(recipe, n, seed, indices=[index], keep_states=True, cache_dir=None)[0]
    grid, factor, integral = ou_path(seed, index, params['ou_s'], params['ou_tau'], 5.)
    rates = dimer_rates(params['J'], .1, .2, j0(params['kF_d'])**2)
    rho0 = run.states.rho[0]
    expected = propagate(rho0, rates, float(integral_at(5., grid, factor, integral)), 5.)
    np.testing.assert_allclose(run.states.rho[-1], expected, atol=2e-5, rtol=0)


def test_single_qubit_continuous_endpoint_and_tiny_initial_coherence():
    from types import SimpleNamespace
    config = SimpleNamespace(t_max=20., dt=.1,
                             dissipator=SimpleNamespace(gamma_const=.1, gamma_coeffs=None))
    grid, continuous, grid_censored, continuous_censored = single_one(config, 'A', 1.)
    assert grid == 20.
    assert grid_censored
    assert continuous == 20.
    assert not continuous_censored
    grid, continuous, grid_censored, continuous_censored = single_one(config, 'A', 1e-20)
    assert grid == 0. and not grid_censored
    assert continuous == 20. and not continuous_censored
    with pytest.raises(ValueError, match='undefined'):
        single_one(config, 'A', 0.)


def test_sensitivity_excludes_any_censored_target_and_checks_metadata(tmp_path):
    from scripts.audit_crossing_labels import sensitivity
    source = {'crossing': np.array([1., 2., 3.]),
              'censored': np.array([False, False, False]),
              'times': np.array([2., 2., 2.]),
              'trajectory_id': np.array([0, 1, 2])}
    np.savez(tmp_path/'predictions_17_18.npz', **source,
             a=np.array([1., 99., 99.]), b=np.array([2., 99., 99.]))
    targets = {17: (np.array([1., 2., 3.]), np.array([1., 2., 3.]),
                    np.array([False, True, False]),
                    np.array([False, False, True]), source)}
    result = sensitivity(tmp_path, '', {'test_seeds': [17], 'model_seeds': [18]},
                         targets, [('a', 'b')])
    assert result['paired_n_total'] == 1
    assert result['coverage']['17']['frozen_vs_grid_censor_mismatch'] == 1
    assert result['coverage']['17']['frozen_vs_continuous_censor_mismatch'] == 1
    assert result['frozen']['mean_mae'] == {'a': 0., 'b': 1.}
    source['trajectory_id'][0] = 9
    with pytest.raises(ValueError, match='metadata mismatch'):
        sensitivity(tmp_path, '', {'test_seeds': [17], 'model_seeds': [18]},
                    targets, [('a', 'b')])
