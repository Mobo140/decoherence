#!/usr/bin/env python3
"""Audit Davies scales and saved K1–K3 tables without changing old diagnostics.

The calculations use the public bath and Hamiltonian functions available in
HEAD. Their file and function hashes identify the code used. The K3 comparison
checks two existing CSVs; it does not rerun Redfield code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import qutip as qt
from scipy.special import j0

from src.physics.kondo_bath import (chain_spin_operators, kondo_collapse_operators,
                                     kondo_rates)
from src.physics.lindblad_systems import two_qubit_hamiltonian

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_K1 = ROOT/'notes/research_20261215/kondo_modulation_sweep.csv'
DEFAULT_K2 = ROOT/'notes/research_20261215/kondo_reactive_sweep.csv'
DEFAULT_K3 = ROOT/'notes/research_20261215/kondo_redfield_compare.csv'
DEFAULT_ARCHIVE = ROOT/'notes/research_20261215/bath_sources/k3_archive.csv'
GRID = np.linspace(0., 2*np.pi, 9)
SEEDS = (11, 23, 37)
INTERACTIONS = ('XXZ', 'TFIM')
PROFILES = ('static', 'bernstein_decay', 'bernstein_rise', 'ou_s03_tau2')
BANDWIDTHS = (10., 30., 100.)
TOL = 1e-10


def source_provenance():
    """Hash the actual source files and exact public function definitions."""
    files = ('src/physics/kondo_bath.py', 'src/physics/lindblad_systems.py')
    functions = (chain_spin_operators, kondo_rates, kondo_collapse_operators,
                 two_qubit_hamiltonian)
    return {
        'source_files_sha256': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
                                for path in files},
        'public_functions_sha256': {
            f'{function.__module__}.{function.__name__}': hashlib.sha256(
                inspect.getsource(function).encode('utf-8')).hexdigest()
            for function in functions},
    }


def distinct(values, tolerance=TOL):
    """Group numerically degenerate sorted values, returning group means."""
    values = np.sort(np.asarray(values, dtype=float))
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('values must be a nonempty finite vector')
    groups = [[float(values[0])]]
    for value in values[1:]:
        if abs(value-groups[-1][-1]) <= tolerance:
            groups[-1].append(float(value))
        else:
            groups.append([float(value)])
    return np.asarray([np.mean(group) for group in groups])


def gap_scales(energies, tolerance=TOL):
    """Minimum distinct-energy spacing and distinct signed-Bohr spacing."""
    levels = distinct(energies, tolerance)
    omega = distinct((np.asarray(energies)[:, None]-np.asarray(energies)[None, :]).ravel(), tolerance)
    return {'distinct_energies': levels.tolist(), 'distinct_bohr_frequencies': omega.tolist(),
            'minimum_distinct_level_gap': float(np.diff(levels).min()) if len(levels) > 1 else None,
            'minimum_distinct_bohr_frequency_gap': float(np.diff(omega).min()) if len(omega) > 1 else None}


def lambda2_xxz(J, x, rho_J=.1, kT=.2):
    """Exact rank-two triplet decay under the project's spin convention."""
    gap = 4*J
    G = gap/(-np.expm1(-gap/kT))
    c = np.pi*rho_J**2/4
    kernel = float(j0(x)**2)
    d = c*(1-kernel)*G/2
    q = c*(1+kernel)*kT/2
    return float(d+3*q)


def physical_scales():
    ops = chain_spin_operators(2)
    kw = {'rho_J': .1, 'kT': .2, 'k_F': 1., 'dim': 2}
    rows = []
    for interaction in INTERACTIONS:
        H = two_qubit_hamiltonian(.8, interaction)
        energies = np.linalg.eigvalsh(H.full())
        gaps = gap_scales(energies)
        for x in GRID:
            rates = kondo_rates(H, ops, [0., float(x)], **kw)
            offdiag = rates.dephasing[~np.eye(len(energies), dtype=bool)]
            operators = kondo_collapse_operators(H, ops, [0., float(x)], **kw)
            liouvillian = qt.liouvillian(H, operators).full()
            eig = np.linalg.eigvals(liouvillian)
            max_damping = float(np.max(-eig.real))
            row = {'interaction': interaction, 'kF_d': float(x), **gaps,
                   'max_offdiagonal_dephasing_coefficient': float(np.max(offdiag)),
                   'max_negative_real_liouvillian_eigenvalue': max_damping,
                   'max_abs_imaginary_liouvillian_eigenvalue': float(np.max(abs(eig.imag)))}
            if interaction == 'XXZ':
                row['exact_rank2_lambda'] = lambda2_xxz(.8, x)
                row['abs_lambda2_spectral_difference'] = abs(max_damping-row['exact_rank2_lambda'])
            rows.append(row)
    return rows


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f'empty table: {path}')
    return rows


def boolean(value):
    if value not in ('True', 'False'):
        raise ValueError(f'invalid boolean: {value!r}')
    return value == 'True'


def grid_index(value):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError('nonfinite distance')
    index = int(np.argmin(abs(GRID-value)))
    if abs(GRID[index]-value) > 1e-10:
        raise ValueError(f'distance outside 9-point grid: {value}')
    return index


def indexed(rows, kind):
    """Validate complete interaction x distance x seed x condition pairing."""
    out = {}
    for row in rows:
        interaction, seed, index = row['interaction'], int(row['seed']), grid_index(row['kF_d'])
        if interaction not in INTERACTIONS or seed not in SEEDS:
            raise ValueError('unexpected interaction or seed')
        if kind == 'K1':
            condition = row['profile']
            if condition not in PROFILES:
                raise ValueError('unexpected K1 profile')
        elif kind == 'K2':
            if row['model'] == 'dissipative' and row['bandwidth'] == '':
                condition = 'dissipative'
            elif row['model'] == 'reactive' and float(row['bandwidth']) in BANDWIDTHS:
                condition = f'reactive_{float(row["bandwidth"]):g}'
            else:
                raise ValueError('unexpected K2 model or bandwidth')
        else:
            condition = 'K3'
            if float(row['t_max']) != 200.:
                raise ValueError('unexpected K3 horizon')
        key = (interaction, index, seed, condition)
        if key in out:
            raise ValueError(f'duplicate row: {key}')
        out[key] = row
    conditions = {'K1': PROFILES, 'K2': ('dissipative', 'reactive_10', 'reactive_30', 'reactive_100'),
                  'K3': ('K3',)}[kind]
    expected = {(typ, i, seed, condition) for typ in INTERACTIONS for i in range(9)
                for seed in SEEDS for condition in conditions}
    if set(out) != expected:
        raise ValueError(f'{kind} grid or pairing incomplete')
    return out


def numeric(row, name):
    value = float(row[name])
    if not np.isfinite(value):
        raise ValueError(f'nonfinite {name}')
    return value


def k1_k2_summary(index, kind, scale_rows):
    conditions = PROFILES if kind == 'K1' else ('dissipative', 'reactive_10', 'reactive_30', 'reactive_100')
    grouped = {}
    spectral_by_parameter = []
    max_consistency = {'secular_ratio': 0., 'thermal_ratio': 0., 'effective_coupling': 0.,
                       'saved_level_gap_vs_public_functions_for_unshifted': 0.,
                       'saved_rate_vs_public_functions_for_unshifted': 0., 'delta_vs_paired_baseline': 0.}
    scale = {(row['interaction'], grid_index(row['kF_d'])): row for row in scale_rows}
    for typ in INTERACTIONS:
        grouped[typ] = {}
        for condition in conditions:
            data = [index[typ, i, seed, condition] for i in range(9) for seed in SEEDS]
            if any(not 0 <= numeric(row, 'T2E') <= 800 for row in data):
                raise ValueError('K1/K2 time outside saved horizon')
            observed = [numeric(row, 'T2E') for row in data if not boolean(row['censored'])]
            medians = []
            for i in range(9):
                values = [numeric(index[typ, i, seed, condition], 'T2E') for seed in SEEDS
                          if not boolean(index[typ, i, seed, condition]['censored'])]
                medians.append(float(np.median(values)) if values else None)
            available_medians = [value for value in medians if value is not None]
            extrema_fields = ('gamma_max', 'rho_j_effective', 'max_decoherence_rate', 'secular_ratio', 'thermal_ratio')
            grouped[typ][condition] = {
                'n': len(data), 'censored': sum(boolean(row['censored']) for row in data),
                'median_T2E_all_27': float(np.median(observed)) if observed else None,
                'median_T2E_observed_n': len(observed),
                'median_T2E_range': ([min(available_medians), max(available_medians)]
                                     if available_medians else [None, None]), 'median_T2E_by_distance': medians,
                'max_diagnostics': {name: max(numeric(row, name) for row in data) for name in extrema_fields},
                'weak_coupling_false': sum(not boolean(row['weak_coupling_ok']) for row in data)}
            if kind == 'K2':
                paired = [numeric(index[typ, i, seed, condition], 'delta_T2E')
                          for i in range(9) for seed in SEEDS
                          if not boolean(index[typ, i, seed, condition]['censored'])
                          and not boolean(index[typ, i, seed, 'dissipative']['censored'])]
                grouped[typ][condition]['median_delta_T2E_paired'] = float(np.median(paired)) if paired else None
                grouped[typ][condition]['median_delta_T2E_observed_pairs_n'] = len(paired)
            if kind == 'K1':
                spectral_ratios = [
                    numeric(index[typ, i, seed, condition], 'gamma_max')
                    * scale[typ, i]['max_negative_real_liouvillian_eigenvalue']
                    / scale[typ, i]['minimum_distinct_bohr_frequency_gap']
                    for i in range(9) for seed in SEEDS]
                grouped[typ][condition]['max_full_spectral_rate_times_gamma_over_bohr_gap'] = max(spectral_ratios)
                for i in range(9):
                    for seed in SEEDS:
                        reference = scale[typ, i]
                        gamma = numeric(index[typ, i, seed, condition], 'gamma_max')
                        spectral_by_parameter.append({
                            'interaction': typ, 'kF_d': float(GRID[i]), 'seed': seed,
                            'profile': condition, 'gamma_max': gamma,
                            'spectral_decay': reference['max_negative_real_liouvillian_eigenvalue'],
                            'minimum_distinct_bohr_frequency_gap': reference['minimum_distinct_bohr_frequency_gap'],
                            'scaled_spectral_over_bohr_gap': gamma*reference['max_negative_real_liouvillian_eigenvalue']
                                                            / reference['minimum_distinct_bohr_frequency_gap'],
                        })
            for i in range(9):
                for seed in SEEDS:
                    row = index[typ, i, seed, condition]
                    gamma, rate = numeric(row, 'gamma_max'), numeric(row, 'max_decoherence_rate')
                    gap = numeric(row, 'min_nonzero_gap')
                    if gamma <= 0 or gap <= 0 or rate < 0:
                        raise ValueError('invalid diagnostic scale')
                    for field, difference in (
                            ('secular_ratio', abs(numeric(row, 'secular_ratio')-rate/gap)),
                            ('thermal_ratio', abs(numeric(row, 'thermal_ratio')-rate/.2)),
                            ('effective_coupling', abs(numeric(row, 'rho_j_effective')-.1*np.sqrt(gamma)))):
                        max_consistency[field] = max(max_consistency[field], float(difference))
                    if kind == 'K1' or condition == 'dissipative':
                        ref = scale[typ, i]
                        max_consistency['saved_level_gap_vs_public_functions_for_unshifted'] = max(
                            max_consistency['saved_level_gap_vs_public_functions_for_unshifted'],
                            abs(gap-ref['minimum_distinct_level_gap']))
                        max_consistency['saved_rate_vs_public_functions_for_unshifted'] = max(
                            max_consistency['saved_rate_vs_public_functions_for_unshifted'],
                            abs(rate-gamma*ref['max_offdiagonal_dephasing_coefficient']))
                    if kind == 'K2':
                        baseline = index[typ, i, seed, 'dissipative']
                        delta = numeric(row, 'T2E')-numeric(baseline, 'T2E')
                        max_consistency['delta_vs_paired_baseline'] = max(
                            max_consistency['delta_vs_paired_baseline'], abs(numeric(row, 'delta_T2E')-delta))
    names = ('gamma_max', 'rho_j_effective', 'max_decoherence_rate', 'secular_ratio', 'thermal_ratio')
    maxima = {name: max(numeric(row, name) for row in index.values()) for name in names}
    if kind == 'K1':
        maxima['full_spectral_rate_times_gamma_over_bohr_gap'] = max(
            item['max_full_spectral_rate_times_gamma_over_bohr_gap']
            for groups in grouped.values() for item in groups.values())
    if kind == 'K2':
        maxima['absolute_delta_T2E'] = max(abs(numeric(row, 'delta_T2E')) for row in index.values())
    by_interaction = ({typ: max(item['max_full_spectral_rate_times_gamma_over_bohr_gap']
                                for item in grouped[typ].values()) for typ in INTERACTIONS}
                      if kind == 'K1' else {})
    return {'grid_points': 9, 'seeds': list(SEEDS), 'n': len(index), 'grid_complete_and_paired': True,
            'by_interaction_and_condition': grouped, 'overall_max_diagnostics': maxima,
            'max_full_spectral_rate_times_gamma_over_bohr_gap_by_interaction': by_interaction,
            'spectral_ratio_by_parameter': spectral_by_parameter,
            'max_absolute_consistency_errors': max_consistency,
            'median_note': ('Medians use only observed, uncensored values. K2 paired-difference medians '
                            'require both the condition and its matched dissipative baseline to be observed. '
                            'An empty group has a null median.')}


def k3_summary(repeated, archived):
    fields = ('max_state_distance', 'final_state_distance', 'max_trace_error',
              'max_hermiticity_error', 'min_redfield_eigenvalue')
    differences = {field: max(abs(numeric(repeated[key], field)-numeric(archived[key], field))
                              for key in repeated) for field in fields}
    by_type = {}
    for typ in INTERACTIONS:
        groups = {}
        for label, rows in (('repeat', repeated), ('archive', archived)):
            subset = [row for key, row in rows.items() if key[0] == typ]
            if any(numeric(row, 'max_state_distance') < 0 or numeric(row, 'final_state_distance') < 0
                   or numeric(row, 'max_trace_error') < 0 or numeric(row, 'max_hermiticity_error') < 0
                   or numeric(row, 'final_state_distance') > numeric(row, 'max_state_distance') + 1e-10
                   for row in subset):
                raise ValueError('invalid K3 absolute norm or error values')
            if any(boolean(row['positive']) != (numeric(row, 'min_redfield_eigenvalue') >= -1e-9) for row in subset):
                raise ValueError('K3 positivity flag inconsistent with eigenvalue tolerance')
            groups[label] = {'n': len(subset), 'nonpositive_flag_count': sum(not boolean(r['positive']) for r in subset),
                'max_state_distance': max(numeric(r, 'max_state_distance') for r in subset),
                'max_final_state_distance': max(numeric(r, 'final_state_distance') for r in subset),
                'max_trace_error': max(numeric(r, 'max_trace_error') for r in subset),
                'max_hermiticity_error': max(numeric(r, 'max_hermiticity_error') for r in subset),
                'minimum_redfield_eigenvalue': min(numeric(r, 'min_redfield_eigenvalue') for r in subset)}
        groups['positivity_flag_mismatches'] = sum(
            boolean(repeated[key]['positive']) != boolean(archived[key]['positive'])
            for key in repeated if key[0] == typ)
        by_type[typ] = groups
    return {'grid_points': 9, 'seeds': list(SEEDS), 'n': len(repeated), 'grid_complete_and_paired': True,
            'by_interaction': by_type, 'max_absolute_repeat_minus_archive_by_field': differences,
            'distance_definition': ('Saved Qobj.norm() on the operator difference is the absolute trace/nuclear norm '
                                    '||rho_R - rho_D||_1, not half the trace norm; no normalization by T2.'),
            'repeat_note': 'Compares saved repeat and archive CSV values; no Redfield solver is invoked.'}


def audit(k1=DEFAULT_K1, k2=DEFAULT_K2, k3=DEFAULT_K3, archive=DEFAULT_ARCHIVE):
    provenance = source_provenance()
    scales = physical_scales()
    k1_index, k2_index = indexed(read_csv(k1), 'K1'), indexed(read_csv(k2), 'K2')
    k3_index, old_index = indexed(read_csv(k3), 'K3'), indexed(read_csv(archive), 'K3')
    return {'source_provenance': provenance, 'parameters': {'J': .8, 'kT': .2, 'rho_J': .1, 'dim': 2,
            'distances': GRID.tolist(), 'degeneracy_tolerance': TOL},
            'definitions': {'level_gap': 'minimum spacing of distinct energy levels',
                'bohr_frequency_gap': 'minimum spacing of distinct signed omega_ab including zero',
                'dephasing': 'maximum off-diagonal entry of kondo_rates.dephasing',
                'spectral_decay': 'maximum -Re eigenvalue of the full 16x16 Davies Liouvillian including Hamiltonian',
                'K1_spectral_ratio': 'gamma_max times full Davies spectral decay divided by minimum signed-Bohr spacing'},
            'scales': scales, 'K1': k1_k2_summary(k1_index, 'K1', scales),
            'K2': k1_k2_summary(k2_index, 'K2', scales), 'K3': k3_summary(k3_index, old_index),
            'input_sha256': {os.path.relpath(Path(p).resolve(), ROOT):
                             hashlib.sha256(Path(p).read_bytes()).hexdigest()
                             for p in (k1, k2, k3, archive)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--k1', type=Path, default=DEFAULT_K1)
    parser.add_argument('--k2', type=Path, default=DEFAULT_K2)
    parser.add_argument('--k3', type=Path, default=DEFAULT_K3)
    parser.add_argument('--k3-archive', type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to((ROOT/'experiments/results').resolve()) or output.is_relative_to((ROOT/'notes').resolve()):
        parser.error('output must be outside saved results and notes')
    if output.exists():
        parser.error('output already exists')
    report = audit(args.k1, args.k2, args.k3, args.k3_archive)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
