"""Evaluate frozen and environment-specific likelihoods for one shift cohort."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from src.data.scenarios import bernstein_coeffs
from src.evaluation.single_likelihood import Bank, SHAPES, TIMES, _integrals, build_bank, predict

MODES = ('nominal', 'slow', 'fast', 'constant', 'jump')
CAP = 8.838119506835938


def corrected_bank(mode: str, seed: int = 20262110, per_shape: int = 1024) -> Bank:
    """Draw from the stated environment with common count in each case."""
    if mode not in MODES or per_shape < 1:
        raise ValueError('unknown environment or invalid bank size')
    rng = np.random.default_rng(seed)
    n = 6 * per_shape
    if mode in ('nominal', 'constant', 'jump'):
        before = rng.uniform(.1, .4, n)
        after = rng.uniform(.1, .4, n) if mode == 'jump' else before
        exposure = before[:, None] * TIMES[None, :]
        # For a jump, v switches at t=2 and the integrated exposure remains continuous.
        needed = 1 - 2 * before
        lifetime = np.where(needed <= 0, 1 / before, 2 + needed / after)
        if mode != 'jump':
            lifetime = 1 / before
        return Bank(exposure, lifetime)
    factor = .75 if mode == 'slow' else 1.2
    rates = factor * 2 * np.asarray([
        bernstein_coeffs(shape, rng, .2)
        for shape in SHAPES for _ in range(per_shape)
    ])
    exposure = rates @ _integrals(TIMES).T
    lo = np.zeros(n)
    hi = np.full(n, 20.)
    for _ in range(44):
        mid = (lo + hi) / 2
        accumulated = np.sum(_integrals(mid) * rates, axis=1)
        lo = np.where(accumulated < 1, mid, lo)
        hi = np.where(accumulated < 1, hi, mid)
    hit = np.sum(_integrals(np.full(n, 20.)) * rates, axis=1) >= 1
    return Bank(exposure, np.where(hit, (lo + hi) / 2, np.inf))


def run_one(path: Path, output: Path, mode: str, primary: Bank, alternative: Bank) -> None:
    if output.exists():
        raise FileExistsError(output)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as data:
        counts_b = data['counts_B'].copy()
        counts_c = data['counts_C'].copy()
        ids = data['id'].copy()
    if len(np.unique(ids)) != len(ids) or counts_b.shape[0] != len(ids) or counts_c.shape[0] != len(ids):
        raise ValueError('duplicate IDs or mismatched count length')
    corrected = corrected_bank(mode)
    result = {'id': ids, 'input_sha256': np.array(digest)}
    for channel, counts in [('B', counts_b), ('C', counts_c)]:
        result[channel], _ = predict(counts, channel, CAP, primary)
        result['alt_' + channel], _ = predict(counts, channel, CAP, alternative)
        result['corrected_' + channel], _ = predict(counts, channel, CAP, corrected)
    np.savez_compressed(output, **result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--root', type=Path, default=Path('experiments/results/single_shift_20261220'))
    args = parser.parse_args()
    primary = build_bank(20262031)
    alternative = build_bank(20262032)
    for mode in MODES:
        run_one(args.root / f'{mode}_{args.seed}.npz', args.root / f'll_{mode}_{args.seed}.npz', mode, primary, alternative)
        print(mode, args.seed, flush=True)


if __name__ == '__main__':
    main()
