#!/usr/bin/env python3
"""Deterministic numerical checks of coherence-floor bounds for dimer readout.

This checks specified examples and inequalities, not an optimal risk constant.
No sampling, fitting or scientific Monte Carlo is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from src.evaluation.dimer_measurements import build_measurement_map, protocol_cells
from src.physics.dimer_modes import (coherence_coordinates, coherence_decay, coherence_matrix,
                                     dimer_rates, threshold_time)

ROOT = Path(__file__).resolve().parents[1]
JS = (.4, .8, 1.2)
KS = (0., .5, 1.)
BUDGETS = (1, 6300, 63000, 189000)
KAPPAS = (1e-5, .001, .01, .1, .25, .5)
DESIGNS = ('five', 'six', 'seven', 'nine')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coords(z):
    z = np.asarray(z, dtype=complex)
    require(z.shape == (6,) and np.isfinite(z).all(), 'expected six finite complex coordinates')
    return np.r_[z.real, z.imag]


def complex_coords(x):
    x = np.asarray(x, dtype=float)
    return x[:6]+1j*x[6:]


def star(x):
    """The norm 2 sum |z_ij| on six complex upper off-diagonals."""
    return float(2*np.sum(abs(complex_coords(x))))


def root_or_midpoint(x, rates):
    """Relative crossing; zero estimate maps to the midpoint of [1/f, 1/s]."""
    if star(x) == 0:
        return (1/rates.rank2 + 1/rates.singlet_triplet)/2
    result = float(threshold_time(x, rates))
    require(np.isfinite(result), 'nonzero coordinate has undefined threshold')
    return result


def deterministic_vectors():
    """Fixed complex modes and arbitrary estimates; no random generation."""
    return [
        np.array([1+.7j, 0, 0, 0, 0, 0], complex),
        np.array([0, 0, 0, 0, .6+.8j, 0], complex),
        np.array([0, 0, 0, .7+.4j, 0, .7+.4j], complex),
        np.array([0, 0, 0, .7+.4j, 0, -.7-.4j], complex),
        np.array([.7+.2j, -.3+.6j, .1-.4j, .4+.7j, -.3+.5j, -.2+.1j], complex),
    ]


def upper_bound_checks(rates):
    """Check root bounds, scale invariance and the stated Lipschitz bound."""
    s, f = rates.singlet_triplet, rates.rank2
    require(0 < s <= rates.rank1 <= f, 'mode-rate ordering required by the bound fails')
    vectors = deterministic_vectors()
    states = []
    for z in vectors:
        x = coords(z)
        offdiag = coherence_matrix(x)
        # Fixed scaling produces a positive physical state in the energy basis.
        multiplier = .2/max(np.linalg.norm(offdiag, ord=2), 1.)
        x *= multiplier
        rho = np.eye(4)/4 + coherence_matrix(x)
        require(np.linalg.eigvalsh(rho).min() >= -1e-14, 'example state is not positive')
        states.append(x)
    errors, normalization, zero_errors, examples, near_examples = [], [], [], [], []
    root_normalization_error = 0.
    estimates = [np.zeros(12)] + states + [coords(np.array([.3-.2j, 0, .4+.1j, .8j, -.2, .5j]))]
    for x in states:
        tx, C0 = root_or_midpoint(x, rates), star(x)
        require(1/f-1e-9 <= tx <= 1/s+1e-9, 'threshold outside rate bounds')
        root_normalization_error = max(root_normalization_error,
                                       abs(float(coherence_decay(x, rates, tx))/C0 - 1/np.e))
        require(root_normalization_error < 1e-12, 'threshold normalization failed')
        for alpha in (1e-8, .2, 1., 7., 1e8):
            phase_scale = alpha*np.exp(.37j)
            transformed = coords(phase_scale*complex_coords(x))
            err = abs(root_or_midpoint(transformed, rates)-tx)
            normalization.append(err)
            require(err <= 1e-8, 'relative threshold is not scale invariant')
        for y in estimates:
            ty = root_or_midpoint(y, rates)
            bound = 2*np.e*star(x-y)/(s*C0)
            diff = abs(tx-ty)
            require(diff <= bound+1e-9, 'upper bound violated')
            errors.append(diff/bound if bound else 0.)
            if star(y) == 0:
                zero_errors.append(diff)
        # Perturb every complex mode, including the a=+b and a=-b examples.
        direction = coords(np.array([.3+.2j, -.4j, .1-.3j, .7+.6j, -.2+.1j, -.5+.4j]))
        direction *= star(x)/star(direction)
        for relative in (1e-4, 1e-7):
            nearby = x + relative*direction
            difference = abs(tx-root_or_midpoint(nearby, rates))
            bound = 2*np.e*star(x-nearby)/(s*C0)
            require(difference <= bound+1e-9, 'nearby-estimate upper bound violated')
            near_examples.append({'source_index': len(examples), 'relative_perturbation': relative,
                                  'absolute_threshold_difference': difference, 'upper_bound': bound})
        examples.append({'C0': C0, 'threshold': tx, 'zero_estimate_threshold': root_or_midpoint(np.zeros(12), rates),
                         'zero_estimate_absolute_error': zero_errors[-1]})
    return {'rate_bounds': [1/f, 1/s], 'zero_estimate': (1/f+1/s)/2,
            'examples': examples, 'max_observed_error_over_bound': max(errors),
            'max_scale_invariance_error': max(normalization),
            'max_root_normalization_error': root_normalization_error,
            'nearby_estimate_checks': near_examples, 'checks': len(errors)}


def inverse_checks(rates):
    """Construct L=P_off A^+ on the full affine 15-coordinate model."""
    target = np.eye(15)[:12]
    result = {}
    for name in DESIGNS:
        measurement = build_measurement_map(rates, protocol_cells(name, .5))
        A = measurement.matrix.reshape(-1, 15)
        L = target @ np.linalg.pinv(A)
        residual = float(np.linalg.norm(L @ A-target, ord=2))
        require(residual < 1e-9 and measurement.identifiable, f'{name} does not identify all coherences')
        spectral = float(np.linalg.norm(L, ord=2))
        # 2 sum |z_i| <= 2 sqrt(6) ||(Re z, Im z)||_2.
        result[name] = {'shape_A': list(A.shape), 'rank_A': int(np.linalg.matrix_rank(A)),
                        'rank_L': int(np.linalg.matrix_rank(L)), 'residual_LA_minus_Poff_spectral': residual,
                        'L_spectral_norm': spectral, 'L_2_to_star_upper': float(2*np.sqrt(6)*spectral),
                        'L_formula': 'P_off @ pinv(A), Moore-Penrose inverse of the full nuisance-inclusive design'}
    return result


def family_state(kappa, p):
    """I/4 + kappa/2 [p|S><T0|+(1-p)|T+><T-|+h.c.]."""
    rho = np.eye(4, dtype=complex)/4
    rho[0, 2] = rho[2, 0] = kappa*p/2
    rho[1, 3] = rho[3, 1] = kappa*(1-p)/2
    return rho


def mixture_root(p, rates):
    s, f = rates.singlet_triplet, rates.rank2
    return float(brentq(lambda t: p*np.exp(-s*t)+(1-p)*np.exp(-f*t)-1/np.e,
                        0., 1/s+1., xtol=1e-12))


def implicit_derivative(p, rates):
    t = mixture_root(p, rates)
    s, f = rates.singlet_triplet, rates.rank2
    slow, fast = np.exp(-s*t), np.exp(-f*t)
    return float((slow-fast)/(p*s*slow+(1-p)*f*fast))


def common_eigenvalues(kappa, p):
    """Eigenvalues in the same fixed +/- basis, not independently sorted."""
    return np.array([.25+kappa*p/2, .25-kappa*p/2,
                     .25+kappa*(1-p)/2, .25-kappa*(1-p)/2])


def hellinger_squared(p, q):
    return float(np.sum((np.sqrt(p)-np.sqrt(q))**2))


def product_hellinger_squared(h2, B):
    require(0 <= h2 < 2, 'invalid one-copy Hellinger squared')
    return float(-2*np.expm1(B*np.log1p(-h2/2)))


def lower_bound_checks(rates):
    s, f = rates.singlet_triplet, rates.rank2
    a = float(-np.expm1(-(f-s)/f)/f)
    require(a > 0, 'lower derivative constant must be positive')
    ps = np.linspace(0, 1, 17)
    derivative = np.asarray([implicit_derivative(float(p), rates) for p in ps])
    require(np.min(derivative) >= a-1e-10, 'implicit derivative lower bound failed')
    derivative_fd_error = 0.
    for p in ps[1:-1]:
        step = 1e-5
        finite = (mixture_root(p+step, rates)-mixture_root(p-step, rates))/(2*step)
        derivative_fd_error = max(derivative_fd_error, abs(finite-implicit_derivative(p, rates)))
    require(derivative_fd_error < 1e-5, 'implicit derivative finite difference mismatch')
    # Columns diagonalize both two-dimensional blocks simultaneously.
    common = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, -1, 0, 0],
                       [0, 0, 1, -1]], dtype=float)/np.sqrt(2)
    records = []
    for B in BUDGETS:
        for kappa in KAPPAS:
            h = min(.25, 1/(8*kappa*np.sqrt(B)))
            minus, plus = .5-h, .5+h
            rminus, rplus = family_state(kappa, minus), family_state(kappa, plus)
            min_eig = min(np.linalg.eigvalsh(rminus).min(), np.linalg.eigvalsh(rplus).min())
            require(min_eig >= 1/16-1e-14, 'family state violates eigenvalue bound')
            transformed = [common.T @ rho @ common for rho in (rminus, rplus)]
            diag_error = max(float(np.max(abs(x-np.diag(np.diag(x))))) for x in transformed)
            require(diag_error < 1e-14, 'family does not share the stated eigenbasis')
            eigen_minus, eigen_plus = common_eigenvalues(kappa, minus), common_eigenvalues(kappa, plus)
            require(np.allclose(np.diag(transformed[0]), eigen_minus, atol=1e-14, rtol=0)
                    and np.allclose(np.diag(transformed[1]), eigen_plus, atol=1e-14, rtol=0),
                    'common eigenvalue ordering mismatch')
            require(abs(star(coherence_coordinates(rminus))-kappa) < 1e-14, 'initial coherence mismatch')
            tminus, tplus = mixture_root(minus, rates), mixture_root(plus, rates)
            module_minus = float(threshold_time(coherence_coordinates(rminus), rates))
            module_plus = float(threshold_time(coherence_coordinates(rplus), rates))
            require(max(abs(module_minus-tminus), abs(module_plus-tplus)) < 1e-8,
                    'analytic curve disagrees with threshold implementation')
            separation = tplus-tminus
            require(separation+1e-10 >= 2*h*a, 'root separation lower bound failed')
            h2 = hellinger_squared(eigen_minus, eigen_plus)
            hb2 = product_hellinger_squared(h2, B)
            upper2 = 16*B*kappa*kappa*h*h
            require(hb2 <= upper2+1e-12 and hb2 <= .25+1e-12, 'product Hellinger bound failed')
            hb = np.sqrt(max(hb2, 0.))
            tv_upper = float(np.sqrt(max(0., -np.expm1(2*B*np.log1p(-h2/2)))))
            require(tv_upper <= hb+1e-12 and hb <= .5+1e-12, 'TV/Hellinger upper bound failed')
            sharp_lower = separation/2*(1-tv_upper)
            require(sharp_lower+1e-10 >= a*h/2, 'sharper two-point lower bound failed')
            record = {'B': B, 'kappa': kappa, 'h': h, 'p_minus': minus, 'p_plus': plus,
                      'min_eigenvalue': float(min_eig), 'simultaneous_diagonalization_error': diag_error,
                      'T_minus': tminus, 'T_plus': tplus, 'root_separation': separation,
                      'derivative_lower_constant': a, 'root_separation_lower': 2*h*a,
                      'H1_squared': h2, 'HB_squared': hb2, 'HB_squared_upper': upper2,
                      'TV_upper_via_affinity': tv_upper, 'HB': float(hb), 'mae_lower': a*h/2,
                      'mae_lower_sharper': sharp_lower}
            if kappa <= .25:
                ep, eq = common_eigenvalues(kappa, 0.), common_eigenvalues(kappa, 1.)
                extreme_h2 = product_hellinger_squared(hellinger_squared(ep, eq), B)
                extreme_h = np.sqrt(extreme_h2)
                upper = np.sqrt(2*B)*kappa
                require(extreme_h <= upper+1e-12, 'endpoint Hellinger bound failed')
                width = 1/s-1/f
                extreme_lower = width/2*max(0., 1-upper)
                record['endpoints'] = {'T0': mixture_root(0., rates), 'T1': mixture_root(1., rates),
                                       'HB': float(extreme_h), 'HB_upper': float(upper),
                                       'threshold_width': width, 'mae_lower': extreme_lower}
                require(abs(record['endpoints']['T0']-1/f) < 1e-8
                        and abs(record['endpoints']['T1']-1/s) < 1e-8, 'endpoint lifetimes differ')
            records.append(record)
    return {'derivative_lower_constant': a, 'minimum_sampled_derivative': float(derivative.min()),
            'max_implicit_derivative_finite_difference_error': derivative_fd_error, 'cases': records}


def run():
    settings = []
    for J in JS:
        for k in KS:
            rates = dimer_rates(J, .1, .2, k)
            settings.append({'J': J, 'k': k, 's': rates.singlet_triplet, 'f': rates.rank2,
                             'rank1': rates.rank1, 'upper_checks': upper_bound_checks(rates),
                             'inverse_checks': inverse_checks(rates),
                             'lower_checks': lower_bound_checks(rates)})
    return {'parameters': {'J': JS, 'k': KS, 'rho_J': .1, 'kT': .2, 'eta': 1.,
                           'budgets': BUDGETS, 'kappas': KAPPAS, 'delay': .5},
            'norm_convention': ('x stores six complex upper entries as six real then six imaginary parts; '
                                '||x||*=2 sum |x_i|. L maps all cell-outcome probability residuals '
                                'to these 12 real coordinates; ||L||2 is Euclidean to Euclidean. '
                                '2 sqrt(6)||L||2 is a certified Euclidean-to-star upper bound.'),
            'hellinger_convention': 'H^2=sum_i (sqrt(p_i)-sqrt(q_i))^2; TV upper bound is from affinity.',
            'notation': 'kappa in this JSON is nu = C_min in the manuscript.',
            'scope': 'Deterministic checks of inequalities and specific states; not an exact minimax constant.',
            'settings': settings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to((ROOT/'experiments/results').resolve()) or out.is_relative_to((ROOT/'notes').resolve()):
        parser.error('output must be outside results and notes')
    if out.exists():
        parser.error('output already exists')
    report = run()
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
