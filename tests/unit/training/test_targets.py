"""Target transformations preserve units on inverse and reject invalid labels."""
import numpy as np
import pytest
from src.training.targets import TargetTransform


@pytest.mark.parametrize('name',['identity','log1p'])
def test_transform_roundtrip_and_zero(name):
    y=np.array([0., .0001, 1., 600.],dtype=np.float32)
    t=TargetTransform(name)
    np.testing.assert_allclose(t.inverse(t.forward(y)),y,rtol=1e-6)


def test_identity_preserves_original_array_and_precision():
    y=np.array([1.,2.],dtype=np.float32)
    assert TargetTransform().forward(y) is y


@pytest.mark.parametrize('bad',[[-1.],[float('nan')],[float('inf')]])
def test_invalid_labels_raise(bad):
    with pytest.raises(ValueError):TargetTransform('log1p').forward(bad)


def test_unknown_transform_raises():
    with pytest.raises(ValueError):TargetTransform('log')
