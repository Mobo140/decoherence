import numpy as np
import pytest
from scripts.single_shift_likelihood import CAP, corrected_bank


def test_constant_and_jump_banks_share_early_record_but_not_lifetimes():
    constant = corrected_bank('constant', per_shape=10)
    jump = corrected_bank('jump', per_shape=10)
    np.testing.assert_array_equal(constant.exposure, jump.exposure)
    assert np.max(np.abs(constant.lifetime-jump.lifetime)) > 1
    rates = constant.exposure[:, 10]
    np.testing.assert_allclose(constant.lifetime, 1/rates)
    np.testing.assert_allclose(jump.exposure[:, 19], rates*1.9)


def test_matched_profile_scaling_and_censored_support():
    slow = corrected_bank('slow', per_shape=10)
    fast = corrected_bank('fast', per_shape=10)
    np.testing.assert_allclose(fast.exposure, slow.exposure * 1.2/.75)
    assert np.all(fast.lifetime <= slow.lifetime)
    assert CAP > 2
    with pytest.raises(ValueError):
        corrected_bank('unknown')
