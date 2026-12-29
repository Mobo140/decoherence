import sys

import numpy as np
import pytest

from scripts import check_static_lower_bounds as check
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time


def test_quadratic_eigenvalues_marginals_and_rotation():
    rng = np.random.default_rng(42)
    for _ in range(10):
        a, b = check.normalize(rng.normal(size=3)), check.normalize(rng.normal(size=3))
        v = check.normalize(rng.normal(size=4))*np.sqrt(.8)
        rho = check.state(v)
        matrix = check.quadratic_matrix(a, b)
        np.testing.assert_allclose(np.linalg.eigvalsh(matrix), [-1, -1, 1, 1], atol=2e-14, rtol=0)
        assert abs(np.trace(matrix)) < 1e-14
        assert check.product(rho, a, b) == pytest.approx(check.rotation_expectation(v, a, b), abs=1e-14)
        assert check.product(rho, a, b) == pytest.approx(v @ matrix @ v, abs=1e-14)
        for p in check.PAULI:
            assert abs(np.trace(rho @ np.kron(p, check.I2))) < 1e-14
            assert abs(np.trace(rho @ np.kron(check.I2, p))) < 1e-14


def test_coherence_weights_and_independent_lifetime_on_both_shells():
    rates = dimer_rates(.8, .1, .2, .5)
    v = check.normalize([.7, .4, -.3, .2])
    for scale in (1., np.sqrt(.7)):
        rho = check.state(v*scale)
        slow, fast = check.decay_weights(v*scale)
        energy = ENERGY_BASIS.conj().T @ rho @ ENERGY_BASIS
        coords = coherence_coordinates(energy)
        for t in (0., 20., 100.):
            value = 2*(slow*np.exp(-rates.singlet_triplet*t)+fast*np.exp(-rates.rank2*t))
            assert check.direct_decay(rho, rates, t) == pytest.approx(value, abs=1e-13)
        assert check.lifetime(rho, rates) == pytest.approx(float(threshold_time(coords, rates)), abs=1e-9)


def test_gradients_and_observable_ranks():
    report = check.derivative_checks()
    assert report['h_gradient_rank'] == 2
    assert report['max_radial_tangent_error'] < 1e-8
    assert report['max_azimuth_tangent_error'] < 1e-8
    assert report['pair_observable_rank'] == 2
    assert report['triple_observable_rank'] == 3
    assert report['pair_plus_h_rank'] == 4
    assert report['triple_plus_h_rank'] == 4


def test_nonparallel_triple_same_joint_laws_distinct_lifetimes():
    witness = check.triple_witness()
    assert all(.5 < x <= 1 for x in witness['norm_squared'])
    assert min(witness['minimum_eigenvalues']) > 0
    assert witness['max_joint_probability_difference'] < 1e-12
    assert abs(np.diff(witness['threshold_times'])[0]) > 1.
    for a, b in witness['settings']:
        assert np.linalg.norm(np.cross(a, b)) > .1


def test_shell_domain_and_exclusive_output(tmp_path, monkeypatch):
    for v in ([0., 0., 0., 0.], [1.01, 0., 0., 0.], [np.nan, 0., 0., 0.]):
        with pytest.raises(ValueError):
            check.state(v)
    path = tmp_path/'existing.json'
    path.write_text('preserve')
    monkeypatch.setattr(sys, 'argv', ['runner', '--output', str(path)])
    with pytest.raises(SystemExit):
        check.main()
    assert path.read_text() == 'preserve'
    monkeypatch.setattr(sys, 'argv', ['runner', '--output', 'experiments/results/blocked.json'])
    with pytest.raises(SystemExit):
        check.main()
