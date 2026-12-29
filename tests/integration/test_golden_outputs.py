"""Behaviour regression: recorded fingerprints must be physically stable.

`scripts.golden_outputs` simulates under every criterion, builds datasets,
applies the noise models, trains every predictor for a few epochs and loads
stored checkpoints and cached trajectories. Its discrete output is compared
exactly; floating-point fingerprints use the documented small solver tolerance
so the same physics remains portable across supported numerical libraries.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import golden_outputs


@pytest.fixture
def restore_global_numpy_state():
    """`compute` reseeds numpy's global generator; put it back afterwards."""
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def test_golden_outputs_match_the_recorded_fingerprints(
    restore_global_numpy_state,
):
    recorded = json.loads(golden_outputs.GOLDEN.read_text())
    computed = json.loads(json.dumps(golden_outputs.compute()))

    assert sorted(computed) == sorted(recorded)
    differences = golden_outputs._diff(recorded, computed)
    assert not differences, "fingerprints changed:\n" + "\n".join(differences)
