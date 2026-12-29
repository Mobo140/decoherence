import numpy as np
from scipy.special import comb
from scripts.single_matched import simulate, exposure, windows_from_counts
from scripts.single_qubit_initial_window import as_dataset

def test_paired_conditions_and_disjoint_splits():
    a = simulate(60, 92)
    b = simulate(60, 92)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(a['counts_B'][:, :, :2], a['counts_C'][:, :, :2])
    assert np.all((a['crossing'] >= 2.5) & (a['crossing'] <= 20))
    ds = as_dataset(dict(windows=windows_from_counts(a['counts_B']), crossing=a['crossing'], times=a['times'], censored=a['censored'], trajectory_id=a['trajectory_id']), 'B', split_seed=11, n_train=40)
    assert not set(ds.train_idx) & set(ds.val_idx)
    changed = a['crossing'].copy()
    changed[:] += 100
    ds2 = as_dataset(dict(windows=windows_from_counts(a['counts_B']), crossing=changed, times=a['times'], censored=a['censored'], trajectory_id=a['trajectory_id']), 'B', split_seed=11, n_train=40)
    np.testing.assert_array_equal(ds.sequences, ds2.sequences)
    np.testing.assert_array_equal(ds.train_idx, ds2.train_idx)

def test_exposure_derivative_is_shared_decay_rate():
    c = np.array([0.05, 0.08, 0.13, 0.17, 0.19])
    t = 4.3
    x = t / 20
    expected = 2 * sum((c[k] * comb(4, k) * x ** k * (1 - x) ** (4 - k) for k in range(5)))
    assert abs((exposure(c, t + 0.0001) - exposure(c, t - 0.0001)) / 0.0002 - expected) < 1e-09

def test_channel_probabilities_against_master_equation():
    from scipy.integrate import solve_ivp
    from scripts.single_matched import TIMES
    x = np.array([[0, 1], [1, 0]], complex)
    y = np.array([[0, -1j], [1j, 0]], complex)
    z = np.diag([1, -1])
    ident = np.eye(2)
    coeff = np.array([0.06, 0.1, 0.18, 0.15, 0.07])
    bloch = np.array([0.3, 0.4, np.sqrt(0.75)])
    omega = 1.3
    rho = (ident + sum((v * p for v, p in zip(bloch, [x, y, z])))) / 2
    for channel in ('B', 'C'):
        jump = (x - 1j * y) / 2 if channel == 'B' else z

        def derivative(t, r):
            v = 2 * sum((coeff[k] * comb(4, k) * (t / 20) ** k * (1 - t / 20) ** (4 - k) for k in range(5)))
            gamma = 2 * v if channel == 'B' else v / 2
            m = r.reshape(2, 2)
            jj = jump.conj().T @ jump
            return (-1j * omega * (z @ m - m @ z) + gamma * (jump @ m @ jump.conj().T - (jj @ m + m @ jj) / 2)).ravel()
        states = solve_ivp(derivative, (0, 2.0), rho.ravel(), t_eval=TIMES, rtol=1e-10, atol=1e-12).y.T.reshape(-1, 2, 2)
        e = exposure(coeff, TIMES)
        phase = 2 * omega * TIMES
        pred = np.column_stack((np.exp(-e) * (bloch[0] * np.cos(phase) - bloch[1] * np.sin(phase)), np.exp(-e) * (bloch[0] * np.sin(phase) + bloch[1] * np.cos(phase)), (1 + bloch[2]) * np.exp(-2 * e) - 1 if channel == 'B' else np.full(20, bloch[2])))
        exact = np.array([[np.trace(s @ p).real for p in (x, y, z)] for s in states])
        np.testing.assert_allclose(pred, exact, atol=1e-09)

def test_model_features_depend_only_on_measured_counts():
    from scripts.single_matched import dataset
    a = simulate(30, 103)
    changed = {key: value.copy() for key, value in a.items()}
    changed['coefficients'][:] = 100000.0
    changed['initial_bloch'][:] = -50
    changed['omega'][:] = -10
    changed['crossing'][:] += 5
    for channel in ('B', 'C'):
        np.testing.assert_array_equal(dataset(a, channel)['windows'], dataset(changed, channel)['windows'])
    left = as_dataset(dataset(a, 'B'), 'B', split_seed=92, n_train=20)
    right = as_dataset(dataset(a, 'C'), 'C', split_seed=92, n_train=20)
    np.testing.assert_array_equal(left.train_idx, right.train_idx)
    np.testing.assert_array_equal(left.val_idx, right.val_idx)

def test_features_match_existing_density_reconstruction():
    from src.blocks.observe import _reconstruction_series
    counts = simulate(8, 24)['counts_B']
    for raw, actual in zip(counts, windows_from_counts(counts)):
        means = 2 * raw.astype(float) / 1000 - 1
        expected = _reconstruction_series([means[:, i] for i in range(3)], None)
        np.testing.assert_allclose(actual[:, 3], expected['purity'], atol=1e-07)
        np.testing.assert_allclose(actual[:, 4], expected['coherence_l1'], atol=1e-07)
