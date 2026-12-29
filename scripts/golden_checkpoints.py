"""Authenticated legacy regression weights, solely for compatibility checks.

The legacy two-qubit model's golden prediction records ValueError; it is not a
recommended model. The same one-qubit bytes historically appeared under three
names. Verify both archives before allowing PickleModelStore to deserialize.
"""

import hashlib
from pathlib import Path


_HASHES = {
    "best_1qubit": "27347f536d1ec5fb2b59e8a6735016cadc1b6ce6439d537eafc4c89fff1dcf76",
    "best_2qubit": "75c6ecf993b924b8833318ac654f75c17969951cd044e33e65bd54496d73e357",
}
_NAMES = {
    "best_1q_sigma_minus": "best_1qubit",
    "best_1qubit": "best_1qubit",
    "best_2qubit": "best_2qubit",
    "decoherence_lstm": "best_1qubit",
}


def verified_checkpoints(cache: Path) -> dict[str, str]:
    """Return historical names to archive stems after checking every digest."""
    for stem, expected in _HASHES.items():
        path = cache / f"{stem}.pt"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Legacy checkpoint SHA-256 mismatch: {path}")
    return _NAMES.copy()
