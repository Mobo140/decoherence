import numpy as np

from scripts.check_prefix_sampling import controlled, differences, prefix_states, shot_matrix
from src.blocks.evolve import States
from src.data.kondo_physics_features import PAULI_NAMES


def test_pathwise_change_and_prefix_invariance():
    report = controlled(seed=2468, n_draws=4)
    assert report['full_late_changed']['changed'] > 0
    assert report['full_vs_prefix_only']['changed'] > 0
    assert report['prefix_only_late_changed']['changed'] == 0
    # The first measured setting consumes only the common prefix before it
    # produces its prefix values; later settings can be displaced.
    assert report['per_feature_full_late_changed']['corr_xx']['changed'] == 0
    assert report['iid_seed_marginal_check']['expected_variance'] == .001


def test_cut_is_strict_and_shots_reproducible():
    times = np.arange(22.)
    a = np.eye(4)/4
    b = np.diag([1., 0, 0, 0])
    original = States(times, [a.copy() for _ in times])
    changed = States(times, [a.copy() if t < 20 else b.copy() for t in times])
    left, right = prefix_states(original, 20.), prefix_states(changed, 20.)
    assert left.times.tolist() == list(np.arange(20.))
    x = shot_matrix(left, 1, settings='tomography', names=PAULI_NAMES)
    y = shot_matrix(right, 1, settings='tomography', names=PAULI_NAMES)
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(x, shot_matrix(left, 1, settings='tomography', names=PAULI_NAMES))
    assert differences(x, y)['changed'] == 0
