import sys

import numpy as np
import pytest

from scripts import check_dimer_split_bounds as check


def test_generic_and_degenerate_seven():
    for degenerate in (False, True):
        data = check.fast_design_witness(check.design_cells(degenerate))
        assert data['cells'] == 7
        assert data['block_rank'] == (1 if degenerate else 7)
        assert data['null_dimension'] == (7 if degenerate else 1)
        assert min(min(spectrum) for spectrum in data['eigenvalues']) > 0
        assert data['max_joint_error'] < 2e-12
        assert data['max_marginal_error'] < 2e-12
        assert abs(data['lifetimes'][0]-data['lifetimes'][1]) > 1
        np.testing.assert_allclose(data['dense_threshold_ratios'], 1/np.e, atol=1e-9, rtol=0)


def test_five_cell_witness_and_modified_setting():
    data = check.counterexample()
    assert [x['nu'] for x in data] == [.5, .1, .01, .001, .0001]
    for record in data:
        np.testing.assert_allclose(record['coherences'], record['nu'], atol=1e-14, rtol=0)
        np.testing.assert_allclose(record['dense_threshold_ratios'], 1/np.e, atol=1e-9, rtol=0)
        assert min(min(spectrum) for spectrum in record['eigenvalues']) > 0
        assert record['original_law_max_error'] < 2e-12
        assert record['modified_law_max_gap'] > 1e-12
        assert abs(record['time_difference']) > 1e-8


def test_rank_with_independent_nuisance_terms():
    rows = check.rank_checks()
    assert len(rows) == 12
    for row in rows:
        assert row['original']['rank'] == 13
        assert row['original']['offdiag_residual'] > 1e-4
        assert row['modified']['rank'] == 14
        assert row['modified']['offdiag_residual'] < 1e-10


def test_cli_never_overwrites(tmp_path, monkeypatch):
    target = tmp_path / 'already.json'
    target.write_text('old')
    monkeypatch.setattr(sys, 'argv', ['check_dimer_split_bounds', '--output', str(target)])
    monkeypatch.setattr(check, 'run', lambda: pytest.fail('must reject existing output first'))
    with pytest.raises(SystemExit):
        check.main()
    assert target.read_text() == 'old'
