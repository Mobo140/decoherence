import sys

import numpy as np
import pytest

from scripts import check_dimer_self_calibration as check


def test_dense_grid_and_degenerate_modes():
    report = check.run()
    for name in ('nine', 'pauli11'):
        group = report['layouts'][name]
        assert group['cases'] == 117
        errors = [x['absolute_error'] for x in group['records'] if x['absolute_error'] is not None]
        assert max(errors) < 1e-6
        records = {x['state']: x['branch'] for x in group['records']}
        assert records['random_0'] == 'singlet_triplet'
        assert records['singlet_triplet_only'] == 'singlet_triplet'
        assert records['rank1_x'] == 'triplet_only'
        assert records['rank2_diagonal'] == 'triplet_only'
        assert records['rank1_plus_rank2'] == 'triplet_only'
        assert records['zero_coherence'] == 'zero_coherence'
        assert records['zero_coherence_nonzero_Mz'] == 'zero_coherence'


def test_input_only_and_recurrence_identity():
    rho = check.test_states()['random_0']
    for layout in check.LAYOUTS:
        data = check.observe(rho, .731, .426, layout)
        result = check.infer(layout, data)
        np.testing.assert_allclose([result['J'], result['k']], [.731, .426], atol=1e-9, rtol=0)
        observed = check.lookup(layout, data)
        m, _ = check.initial_vectors(layout, observed)
        e1, d = check.extract_D(layout, observed, m)
        assert 0 < e1 < 1
        rate = check.dimer_rates(.731, .1, .2, .426)
        es = np.exp(-rate.singlet_triplet*check.H)
        a, b = es*np.cos(4*.731*check.H), es**2
        np.testing.assert_allclose(d[2], 2*a*d[1]-b*d[0], atol=2e-14, rtol=0)
        np.testing.assert_allclose(d[3], 2*a*d[2]-b*d[1], atol=2e-14, rtol=0)


def test_bad_observations_and_exclusive_output(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        check.infer('nine', np.zeros((2, 3)))
    target = tmp_path/'existing.json'
    target.write_text('old')
    monkeypatch.setattr(sys, 'argv', ['check_dimer_self_calibration', '--output', str(target)])
    monkeypatch.setattr(check, 'run', lambda: pytest.fail('must reject existing output first'))
    with pytest.raises(SystemExit):
        check.main()
    assert target.read_text() == 'old'


def test_quadrupole_labels_and_small_generic_signal():
    examples = check.test_states()
    for name, pair in (('rank2_zx', 'ZX'), ('rank2_yz', 'YZ')):
        rho = examples[name]
        observed = check.observe(rho, .8, .5, 'pauli11')
        data = check.lookup('pauli11', observed)
        assert abs(data[(0, pair)][2]) > .01
        other = 'YZ' if pair == 'ZX' else 'ZX'
        assert abs(data[(0, other)][2]) < 1e-12
    rho = check.energy_state([(0, 1, 1e-6+1e-6j)])
    for layout in check.LAYOUTS:
        result = check.infer(layout, check.observe(rho, .731, .426, layout))
        assert result['branch'] == 'singlet_triplet'
        np.testing.assert_allclose([result['J'], result['k']], [.731, .426], atol=2e-6, rtol=0)
