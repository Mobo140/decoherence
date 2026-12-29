import itertools

import numpy as np
import pytest

from scripts import check_cartesian_readout as check


def test_integer_witnesses_and_all_permutations():
    witnesses = check.transformed_witnesses()
    patterns = [c for c in itertools.combinations(check.ALL, 4)
                if check.classify(c) == 'intersecting']
    assert len(patterns) == len(witnesses) == 36
    for cells in patterns:
        a, b, scale = witnesses[cells]
        assert int(a @ a) == 100*scale
        assert int(b @ b) == 160*scale
        for i, j in cells:
            assert check.rotation(a)[i, j] == check.rotation(b)[i, j]
        assert not np.isclose(check.ratio(a), check.ratio(b))


def test_disjoint_stars_identity_and_rank():
    patterns = [c for c in itertools.combinations(check.ALL, 4)
                if check.classify(c) == 'disjoint_stars']
    assert len(patterns) == 9
    assert all(check.star_check(c) == 3 for c in patterns)


def test_all_cases_grid_and_sufficiency():
    report = check.run()
    assert report['counts'] == {'missing_axis': 81, 'intersecting': 36, 'disjoint_stars': 9}
    assert report['max_joint_error'] < 1e-12
    assert report['minimum_lifetime_gap'] > 1e-7
    assert report['sufficiency']['eight_rank'] == 14
    assert report['sufficiency']['eight_offdiag_residual'] < 1e-10
    assert report['sufficiency']['five_max_lifetime_error'] < 1e-7
    assert report['sufficiency']['three_pure_max_lifetime_error'] < 1e-7


def test_reject_equal_witness():
    rho = np.eye(4)/4
    with pytest.raises(AssertionError, match='undefined'):
        check.verify_pair(((0, 0),), rho, rho, check.RATES[0])


def test_undefined_ratio_and_invalid_density():
    assert np.isnan(check.ratio((0, 0, 0, 1)))
    assert np.isnan(check.ratio((1, 0, 0, 0)))
    bad = np.eye(4, dtype=complex)/4
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match='invalid density'):
        check.verify_pair(((0, 0),), bad, np.eye(4)/4, check.RATES[0])
    bad = np.diag([-.1, .2, .4, .5])
    with pytest.raises(ValueError, match='invalid density'):
        check.verify_pair(((0, 0),), bad, np.eye(4)/4, check.RATES[0])


def test_output_outside_project_even_through_symlink(tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(project, target_is_directory=True)
    with pytest.raises(ValueError, match='outside the project'):
        check.validate_output(alias / 'out.json', project)
    output = tmp_path / 'outside.json'
    assert check.validate_output(output, project) == output
    output.write_text('{}')
    with pytest.raises(ValueError, match='already exists'):
        check.validate_output(output, project)
