import numpy as np
import pytest

from scripts import check_dimer_self_lower as check


@pytest.fixture(scope='module')
def result():
    return check.run()


def test_eight_cell_physical_counterexamples(result):
    intervals = result['lifetime_intervals_J_0_6']
    assert intervals[0][1] < intervals[1][0]
    assert len(result['eight_cells']) == 9
    for item in result['eight_cells']:
        assert len(item['cells']) == 8
        assert item['rank'] == [13, 13]
        assert item['diagonal_rank'] == [1, 1]
        assert item['intersection_dimension'] >= 2
        assert max(item['coherence_row_residual']) < 1e-9
        assert item['unscaled_residual'] < 1e-10
        assert item['dense_unscaled_max_difference'] < 1e-10
        assert item['dense_probability_max_difference'] < 1e-11
        assert min(item['minimum_eigenvalue']) > 0
        assert min(item['coherence_at_preparation']) > 0
        for i in range(2):
            value = item['thresholds'][i]
            assert intervals[i][0] <= value['modes'] <= intervals[i][1]
            assert value['modes'] == pytest.approx(value['dense'], abs=1e-7)
        assert item['thresholds'][0]['modes'] < item['thresholds'][1]['modes']


def test_ten_cell_examples_and_compensating_populations(result):
    nozz, zz = result['ten_cells']
    assert nozz['sector'] == 'without_ZZ'
    assert all(name != 'ZZ' for name, _ in nozz['cells'])
    assert zz['sector'] == 'with_ZZ' and ['ZZ', 1] in zz['cells']
    assert [(s, t) for s, t in zz['cells'] if s == 'XY'] == [('XY', 0), ('XY', 1.5)]
    for item in (nozz, zz):
        assert item['null_dimension'] >= 1
        assert min(item['minimum_eigenvalue']) > 0
        assert item['dense_unscaled_max_difference'] < 1e-10
        assert item['dense_probability_max_difference'] < 1e-11
        assert abs(item['thresholds'][0]['modes']-item['thresholds'][1]['modes']) > 1
    coeff = np.array(zz['operator_coefficients'])
    assert np.min(np.abs(coeff[:, 0])) > 1e-3
    assert np.linalg.norm(coeff[:, 2:]) > 1e-3
    assert np.linalg.norm(coeff[0, 2:]-coeff[1, 2:]) > 1e-5


def test_perturbations_remain_density_operators(result):
    for item in result['eight_cells']+result['ten_cells']:
        j = item['J']
        p = np.array([1., *([np.exp(-4*j/.2)]*3)])
        p /= p.sum()
        for real, imag in zip(item['energy_operators_real'], item['energy_operators_imag']):
            op = np.array(real)+1j*np.array(imag)
            rho = np.diag(p)+item['epsilon']*op
            np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)
            assert np.trace(rho) == pytest.approx(1, abs=1e-12)
            assert np.linalg.eigvalsh(rho).min() > 0
