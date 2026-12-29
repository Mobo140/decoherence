import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import comb

from scripts.single_matched import TIMES, exposure
from scripts.single_shift import MODES, generate, measured_counts, predict


def test_cohorts_are_reproducible_matched_and_disjoint():
    for mode in MODES:
        result = generate(mode, 42, 12)
        repeat = generate(mode, 42, 12)
        for key in result:
            np.testing.assert_array_equal(result[key], repeat[key])
        assert result['counts_B'].shape == (12, 20, 3)
        np.testing.assert_array_equal(result['counts_B'][:, :, :2], result['counts_C'][:, :, :2])
        assert np.all((result['truth'] > 2) & (result['truth'] <= 20))
        if mode in ('constant', 'jump'):
            assert np.all(result['shape'] == 0)
        else:
            np.testing.assert_array_equal(result['shape'], np.arange(12) % 6)
            factor = {'nominal': 1., 'slow': .75, 'fast': 1.2}[mode]
            for i, t in enumerate(result['truth']):
                assert abs(float(factor * exposure(result['coefficients'][i], t)) - 1) < 1e-10
    assert not np.array_equal(generate('nominal', 42, 12)['counts_B'], generate('slow', 42, 12)['counts_B'])
    assert not np.array_equal(generate('nominal', 42, 12)['counts_B'], generate('nominal', 43, 12)['counts_B'])


def test_future_jump_does_not_change_prefix(monkeypatch):
    import scripts.single_shift as shift

    original_rng = np.random.default_rng

    class FixedFuture:
        def __init__(self, value):
            self.value = value

        def uniform(self, low, high):
            assert (low, high) == (.1, .4)
            return self.value

    def generate_with_future(value):
        def factory(seed):
            if isinstance(seed, np.random.SeedSequence) and seed.spawn_key == (4, 4):
                return FixedFuture(value)
            return original_rng(seed)

        monkeypatch.setattr(shift.np.random, 'default_rng', factory)
        return shift.generate('jump', 17, 12)

    slow = generate_with_future(.1)
    fast = generate_with_future(.4)
    np.testing.assert_array_equal(slow['counts_B'], fast['counts_B'])
    np.testing.assert_array_equal(slow['counts_C'], fast['counts_C'])
    np.testing.assert_array_equal(slow['rates'][:, 0], fast['rates'][:, 0])
    assert np.all(slow['rates'][:, 1] == .1)
    assert np.all(fast['rates'][:, 1] == .4)
    assert np.all(slow['truth'] > fast['truth'])


def test_predict_receives_no_truth_or_rate():
    class Recorder:
        def __init__(self):
            self.windows = []
        def predict(self, w, t, horizon):
            self.windows.append(np.array(w, copy=True))
            return type('Prediction', (), {'t_decoh_predicted': t + horizon})()
    data = generate('jump', 17, 4)
    model = Recorder()
    first = predict(data['counts_B'], [model])
    seen = np.array(model.windows)
    data['truth'][:] = 900
    data['rates'][:] = 900
    second = predict(data['counts_B'], [model])
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(seen, np.array(model.windows[4:]))


def test_two_channel_means_obey_lindblad_equations():
    # The B and C rates have matching transverse dynamics and different z dynamics.
    x = np.array([[0, 1], [1, 0]], complex)
    y = np.array([[0, -1j], [1j, 0]], complex)
    z = np.diag([1, -1]); r = np.array([.3, .4, np.sqrt(.75)])
    initial = (np.eye(2) + sum(v * op for v, op in zip(r, (x, y, z)))) / 2
    for channel in ('B', 'C'):
        jump = (x - 1j * y) / 2 if channel == 'B' else z
        def rhs(t, state):
            rho = state.reshape(2, 2); rate = .4 if channel == 'B' else .1
            jj = jump.conj().T @ jump
            return (-1j * 1.2 * (z @ rho - rho @ z) + rate * (jump @ rho @ jump.conj().T - (jj @ rho + rho @ jj) / 2)).ravel()
        states = solve_ivp(rhs, (0, 2), initial.ravel(), t_eval=TIMES, rtol=1e-10, atol=1e-12).y.T.reshape(-1, 2, 2)
        expected = np.column_stack((np.exp(-.2 * TIMES) * (r[0] * np.cos(2.4 * TIMES) - r[1] * np.sin(2.4 * TIMES)), np.exp(-.2 * TIMES) * (r[0] * np.sin(2.4 * TIMES) + r[1] * np.cos(2.4 * TIMES)), (1 + r[2]) * np.exp(-.4 * TIMES) - 1 if channel == 'B' else np.full(20, r[2])))
        actual = np.array([[np.trace(s @ p).real for p in (x, y, z)] for s in states])
        np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_frozen_hash_verification_rejects_modified_weights(tmp_path):
    import hashlib
    import json
    import pytest
    from pathlib import Path
    from scripts.single_shift import verify_frozen
    weights = tmp_path / 'model.pt'
    weights.write_bytes(b'original')
    source_digest = hashlib.sha256(Path('scripts/single_matched.py').read_bytes()).hexdigest()
    record = {'model.pt': hashlib.sha256(weights.read_bytes()).hexdigest(),
              'script_sha256': source_digest}
    (tmp_path / 'frozen.json').write_text(json.dumps(record))
    verify_frozen(tmp_path)
    weights.write_bytes(b'modified')
    with pytest.raises(ValueError, match='artifact changed'):
        verify_frozen(tmp_path)
