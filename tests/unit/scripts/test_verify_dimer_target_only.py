import numpy as np
import pytest

from scripts import verify_dimer_target_only as audit


def table(n, sizes):
    arr = np.zeros((n, len(sizes), 4), dtype=int)
    arr[:, :, 0] = sizes
    return arr


def test_protocol_axes_and_nested_counts():
    audit.verify_orientations()
    n = 2
    data = {'J': np.ones(n), 'counts_R20': table(n, [3600]*7),
            'counts_T20': table(n, [4127]*7+[4873]*7),
            'counts_T9': table(n, [7000]*9), 'counts_R160': table(n, [5400]*7),
            'counts_Known': table(n, [9000]*7), 'references_R20': table(n, [3780, 34020]),
            'references_R160': table(n, [2520, 22680])}
    audit.verify_budgets(data)
    data['counts_T9'][0, 0] = [0, 7000, 0, 0]
    with pytest.raises(ValueError, match='not nested'):
        audit.verify_budgets(data)


def test_small_synthetic_replay_summary_and_dense(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from scripts import dimer_joint_budget as joint
    from scripts import dimer_target_only_study as study
    from src.evaluation.dimer_generator import infer_generator
    from src.evaluation.dimer_recalibrated import lifetimes

    seed = 19876
    data = joint.make_cases(seed, 1)
    data['truth'] = lifetimes(data['states'], data['J'], data['k'])
    data.update(study.draw_counts(data, seed))
    n = len(data['J'])
    for key in ('predictions', 'J_hat', 'k_hat', 'loss'):
        data[key] = np.zeros((n, 5))
    data['fallback'] = np.zeros((n, 5), dtype=bool)
    data['converged'] = np.ones((n, 5), dtype=bool)
    data['loss'][:, [0, 3, 4]] = np.nan
    for col, method, delay in ((0, 'R20', 20), (3, 'R160', 160), (4, 'Known', 0)):
        if method == 'Known':
            j, k = data['J'], data['k']
        else:
            fit = infer_generator(data['references_'+method], delay)
            j, k = fit.J, fit.k
        fit = audit.calibrated_predict('seven', data['counts_'+method], j, k)
        data['J_hat'][:, col], data['k_hat'][:, col] = j, k
        data['predictions'][:, col], data['fallback'][:, col] = fit.time, fit.fallback
    for col in (1, 2):
        data['J_hat'][:, col], data['k_hat'][:, col] = .8, .5
        data['predictions'][:, col], data['loss'][:, col] = 100, 1
    monkeypatch.setattr(audit, 'predict', lambda name, count: SimpleNamespace(
        time=np.array([100.]), J=np.array([.8]), k=np.array([.5]),
        loss=np.array([1.]), fallback=np.array([False]), converged=np.array([True])))
    audit.verify_budgets(data)
    audit.verify_forecasts(data, fit_indices=[0, 4])
    audit.verify_dense(data)
    summary = study.summarize([(seed, data)])
    audit.verify_summary({seed: data}, summary)
    import hashlib
    import inspect
    import json
    from src.physics.kondo_bath import bath_rate

    monkeypatch.setitem(audit.SEEDS, 'pilot', (seed,))
    monkeypatch.setitem(audit.PER_BIN, 'pilot', 1)
    archive_path = tmp_path/f'seed_{seed}.npz'
    np.savez_compressed(archive_path, **data)
    summary_path = tmp_path/'summary.json'
    summary_path.write_text(json.dumps(summary))
    manifest = {'phase': 'pilot', 'seeds': [seed], 'n_per_stratum_seed': 1, 'budget': 63000,
                'methods': list(audit.METHODS), 'outcome_order': ['++', '+-', '-+', '--'],
                'design': {'R20': [3600, 3780, 34020], 'T20': [4127, 4873], 'T9': [7000],
                           'R160': [5400, 2520, 22680], 'Known': [9000]},
                'shots_time': {'R20': 682290, 'T20': 682220, 'T9': 42000, 'R160': 3630060, 'Known': 0},
                'delay_max': {'R20': 20, 'T20': 20, 'T9': 1.5, 'R160': 160, 'Known': 0},
                'truth': 'continuous relative l1 threshold', 'g': .1, 'theta': .2,
                'loss_nan': 'not applicable to R20, R160, Known', 'boundary_tolerance': 1e-8,
                'raw_sha256': {archive_path.name: audit.sha(archive_path)},
                'summary_sha256': audit.sha(summary_path),
                'source_sha256': {name: audit.sha(audit.ROOT/name) for name in audit.SOURCES},
                'bath_rate_source_sha256': hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    report = audit.verify_phase(tmp_path, 'pilot')
    assert report['rows'] == 9 and report['repeated_fit_indices'] == {str(seed): [0, 4]}
    (tmp_path/'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='summary hash'):
        audit.verify_phase(tmp_path, 'pilot')
    summary['contrasts']['T20_minus_R20']['interval_95'][0] += 1
    with pytest.raises(ValueError, match='contrast'):
        audit.verify_summary({seed: data}, summary)
    data['predictions'][0, 1] += 1
    with pytest.raises(ValueError, match='fit predictions'):
        audit.verify_forecasts(data, fit_indices=[0])
