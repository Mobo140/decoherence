import sys

import numpy as np
import pytest

from scripts import audit_bath_scales as audit


def test_degenerate_grouping_and_signed_bohr_gap():
    xxz = audit.gap_scales([-2.4, .8, .8+1e-13, .8-1e-13])
    assert xxz['minimum_distinct_level_gap'] == pytest.approx(3.2)
    assert xxz['minimum_distinct_bohr_frequency_gap'] == pytest.approx(3.2)
    assert len(xxz['distinct_bohr_frequencies']) == 3
    e = np.sqrt(4+.8**2)
    tfim = audit.gap_scales([-e, -.8, .8, e])
    assert tfim['minimum_distinct_level_gap'] == pytest.approx(e-.8)
    assert tfim['minimum_distinct_bohr_frequency_gap'] == pytest.approx(1.6-(e-.8))
    assert 0 in tfim['distinct_bohr_frequencies']
    with pytest.raises(ValueError):
        audit.distinct([0., np.nan])


def test_davies_spectrum_and_exact_triplet_rank_two():
    provenance = audit.source_provenance()
    assert len(provenance['source_files_sha256']) == 2
    assert len(provenance['public_functions_sha256']) == 4
    rows = audit.physical_scales()
    assert len(rows) == 18
    xxz = [row for row in rows if row['interaction'] == 'XXZ']
    assert max(row['abs_lambda2_spectral_difference'] for row in xxz) < 1e-12
    tfim_zero = next(row for row in rows if row['interaction'] == 'TFIM' and row['kF_d'] == 0)
    assert tfim_zero['max_negative_real_liouvillian_eigenvalue'] > tfim_zero['max_offdiagonal_dephasing_coefficient'] + .003


def _rows(kind):
    conditions = {'K1': audit.PROFILES, 'K2': ('dissipative', 'reactive_10', 'reactive_30', 'reactive_100'),
                  'K3': ('K3',)}[kind]
    result = []
    for interaction in audit.INTERACTIONS:
        for x in audit.GRID:
            for seed in audit.SEEDS:
                for condition in conditions:
                    row = {'interaction': interaction, 'kF_d': str(x), 'seed': str(seed)}
                    if kind == 'K1':
                        row['profile'] = condition
                    elif kind == 'K2':
                        row['model'] = 'dissipative' if condition == 'dissipative' else 'reactive'
                        row['bandwidth'] = '' if condition == 'dissipative' else condition.split('_')[1]
                    else:
                        row.update(t_max='200.0', max_state_distance='.02', final_state_distance='.01',
                                   max_trace_error='1e-15', max_hermiticity_error='0',
                                   min_redfield_eigenvalue='-1e-10', positive='True')
                    result.append(row)
    return result


def test_pairing_grid_duplicates_and_k3_absolute_comparison():
    rows = _rows('K1')
    assert len(audit.indexed(rows, 'K1')) == 216
    with pytest.raises(ValueError, match='incomplete'):
        audit.indexed(rows[:-1], 'K1')
    with pytest.raises(ValueError, match='duplicate'):
        audit.indexed(rows+[rows[0]], 'K1')
    k3 = _rows('K3')
    old = audit.indexed(k3, 'K3')
    repeated = audit.indexed([dict(row) for row in k3], 'K3')
    changed = next(iter(repeated.values()))
    changed['final_state_distance'] = '.015'
    result = audit.k3_summary(repeated, old)
    assert result['max_absolute_repeat_minus_archive_by_field']['final_state_distance'] == pytest.approx(.005)
    assert 'not half' in result['distance_definition']
    assert sum(result['by_interaction'][typ]['positivity_flag_mismatches'] for typ in audit.INTERACTIONS) == 0


def test_cli_forbids_replacement_and_protected_locations(tmp_path, monkeypatch):
    output = tmp_path/'existing.json'
    output.write_text('keep')
    monkeypatch.setattr(sys, 'argv', ['runner', '--output', str(output)])
    with pytest.raises(SystemExit):
        audit.main()
    assert output.read_text() == 'keep'
    monkeypatch.setattr(sys, 'argv', ['runner', '--output', 'experiments/results/blocked.json'])
    with pytest.raises(SystemExit):
        audit.main()


def test_saved_tables_when_available():
    paths = (audit.DEFAULT_K1, audit.DEFAULT_K2, audit.DEFAULT_K3, audit.DEFAULT_ARCHIVE)
    if not all(path.exists() for path in paths):
        pytest.skip('saved audit CSVs are not available')
    report = audit.audit()
    assert report['K1']['grid_complete_and_paired'] and report['K1']['n'] == 216
    assert report['K2']['grid_complete_and_paired'] and report['K2']['n'] == 216
    assert report['K3']['grid_complete_and_paired'] and report['K3']['n'] == 54
    for key in ('K1', 'K2'):
        assert max(report[key]['max_absolute_consistency_errors'].values()) < 1e-10
        for groups in report[key]['by_interaction_and_condition'].values():
            for entry in groups.values():
                assert entry['median_T2E_range'][0] <= entry['median_T2E_all_27'] <= entry['median_T2E_range'][1]
    k1 = report['K1']
    assert k1['overall_max_diagnostics']['full_spectral_rate_times_gamma_over_bohr_gap'] == pytest.approx(
        max(k1['max_full_spectral_rate_times_gamma_over_bohr_gap_by_interaction'].values()))
    assert k1['max_full_spectral_rate_times_gamma_over_bohr_gap_by_interaction']['TFIM'] > .2
    assert all(report['K3']['by_interaction'][typ]['positivity_flag_mismatches'] == 0
               for typ in audit.INTERACTIONS)


def test_k2_paired_delta_medians_and_censor_exclusion():
    paths = (audit.DEFAULT_K1, audit.DEFAULT_K2)
    if not all(path.exists() for path in paths):
        pytest.skip('saved audit CSVs are not available')
    scales = audit.physical_scales()
    index = {key: dict(row) for key, row in audit.indexed(audit.read_csv(audit.DEFAULT_K2), 'K2').items()}
    result = audit.k1_k2_summary(index, 'K2', scales)
    expected = {'XXZ': [.7838572141177167, 1.1440337760787287, 1.4399432669716106],
                'TFIM': [.5283383281592222, .7071970309636129, .8955037441066622]}
    for typ, values in expected.items():
        for condition, value in zip(('reactive_10', 'reactive_30', 'reactive_100'), values):
            record = result['by_interaction_and_condition'][typ][condition]
            assert record['median_delta_T2E_observed_pairs_n'] == 27
            assert record['median_delta_T2E_paired'] == pytest.approx(value, abs=1e-12)
    # Exclude a censored baseline and a different censored reactive arm.
    index['XXZ', 0, 11, 'dissipative']['censored'] = 'True'
    index['XXZ', 0, 23, 'reactive_10']['censored'] = 'True'
    result = audit.k1_k2_summary(index, 'K2', scales)
    record = result['by_interaction_and_condition']['XXZ']['reactive_10']
    observed = [float(index['XXZ', i, seed, 'reactive_10']['delta_T2E'])
                for i in range(9) for seed in audit.SEEDS
                if index['XXZ', i, seed, 'reactive_10']['censored'] == 'False'
                and index['XXZ', i, seed, 'dissipative']['censored'] == 'False']
    assert record['median_delta_T2E_observed_pairs_n'] == 25
    assert record['median_delta_T2E_paired'] == pytest.approx(np.median(observed))
    assert record['median_T2E_observed_n'] == 26
    # An entirely censored condition has null medians, not horizon estimates.
    for i in range(9):
        for seed in audit.SEEDS:
            index['XXZ', i, seed, 'reactive_100']['censored'] = 'True'
    record = audit.k1_k2_summary(index, 'K2', scales)['by_interaction_and_condition']['XXZ']['reactive_100']
    assert record['median_T2E_all_27'] is None and record['median_T2E_range'] == [None, None]
    assert record['median_delta_T2E_paired'] is None
    assert record['median_delta_T2E_observed_pairs_n'] == 0
