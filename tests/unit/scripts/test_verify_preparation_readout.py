import json
import sys

import numpy as np
import pytest

from scripts import verify_preparation_readout as check
from src.physics.dimer_modes import ENERGY_BASIS, coherence_coordinates, dimer_rates, threshold_time


def test_principal_block_ideal_and_noisy_matches_module():
    report = check.reconstruction_check(n=24, shots=15750, seed=12)
    assert report['max_ideal_error_vs_true'] < 1e-12
    assert report['max_ideal_difference_vs_module'] < 1e-12
    assert report['max_noisy_difference_vs_module'] < 1e-12
    assert report['minimum_density_eigenvalue'] >= -1e-12
    with pytest.raises(ValueError):
        check.block_epsilon(np.ones((4, 4)))


def test_independent_lifetime_and_depolarization_invariance():
    rng = np.random.default_rng(42)
    vector = rng.normal(size=4)+1j*rng.normal(size=4)
    vector /= np.linalg.norm(vector)
    pure = np.outer(vector, vector.conj())
    for k in (0., .5, 1.):
        rates = dimer_rates(.8, .1, .2, k)
        energy = ENERGY_BASIS.conj().T @ pure @ ENERGY_BASIS
        expected = float(threshold_time(coherence_coordinates(energy), rates))
        for epsilon in (0., .1, .3, .5):
            rho = (1-epsilon)*pure+epsilon*np.eye(4)/4
            assert check.direct_lifetime(rho, rates) == pytest.approx(expected, abs=1e-9)


def test_generic_and_dependent_two_setting_pure_aliases():
    report = check.two_setting_witnesses()
    assert report['generic']['symmetric_dyad_rank_mod_identity'] == 2
    for name in ('generic', 'swapped'):
        witness = report[name]
        assert min(witness['min_eigenvalues']) >= -1e-12
        assert witness['max_joint_law_difference'] < 1e-12
        first, second = witness['threshold_times']
        assert first == pytest.approx(report['rate_rank2_inverse'], abs=1e-8)
        assert second > first+1


def test_parallel_triple_depolarization_alias():
    report = check.parallel_depolarized_alias()
    assert min(report['min_eigenvalues']) >= -1e-12
    assert report['max_joint_law_difference'] < 1e-12
    assert abs(np.diff(report['threshold_times'])[0]) > 1


def test_independent_bootstrap_and_output_guards(tmp_path, monkeypatch):
    result = check.independent_bootstrap([np.full(3, 2.), np.full(7, -2.)], 1, draws=100)
    assert result['estimate'] == pytest.approx(0.)
    assert result['interval'] == pytest.approx([0., 0.])
    existing = tmp_path/'existing.json'
    existing.write_text('preserved')
    monkeypatch.setattr(sys, 'argv', ['runner', '--theory', '--output', str(existing)])
    with pytest.raises(SystemExit):
        check.main()
    assert existing.read_text() == 'preserved'
    monkeypatch.setattr(sys, 'argv', ['runner', '--theory', '--output', 'experiments/results/blocked.json'])
    with pytest.raises(SystemExit):
        check.main()


def test_archive_hash_rejection(tmp_path):
    (tmp_path/'control.npz').write_bytes(b'changed')
    manifest = {'schema': 'dimer_preparation_readout_v1', 'phase': 'pilot',
                'n_per_stratum': 12, 'control_seed': 152790, 'control_n_per_stratum': 2048,
                'g': .1, 'theta': .2, 'eta': 1.,
                'source_sha256': {}, 'levels': [0., .1, .3],
                'budgets': [6300, 63000], 'J': [.4, .8, 1.2], 'k': [0., .5, 1.],
                'designs': ['three', 'four', 'seven', 'nine'],
                'methods': ['three_pure', 'three_known', 'four', 'seven', 'nine'],
                'primary': '63000/0.1/four_minus_three_pure', 'bootstrap_seed': 152809,
                'bootstrap_resamples': 5000, 'seeds': [152791],
                'cells': {'three': ['XX', 'YY', 'ZZ'], 'four': ['XX', 'YY', 'ZZ', 'UV'],
                          'seven': ['XY', 'YX', 'YZ', 'ZY', 'ZX', 'XZ', 'UV'],
                          'nine': [a+b for a in 'XYZ' for b in 'XYZ']},
                'outcomes': ['++', '+-', '-+', '--'], 'raw_sha256': {'control.npz': 'wrong', 'seed_152791.npz': 'wrong'}}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='hash mismatch'):
        check.verify_archive(tmp_path)
