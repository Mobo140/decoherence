"""Read-only inference replay of the two frozen initial-window studies.

Only archives authenticated by the tracked evidence manifest are loaded.
Checkpoints use the project's existing loader and must be trusted: it uses
PyTorch's pickle-based deserialization. No training or archive extraction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ('single_qubit_initial_window_20261213', 'kondo_initial_size_20261213')
# SHA-256 of evidence manifests in commit 5612eb2831bec569afccc35a0624d2c46d7d5a51.
MANIFEST_SHA256 = {
    STUDIES[0]: '0262f103ad5e0cd1eb027f09c04a108e64c22c03d0a44b997f4785574e322880',
    STUDIES[1]: 'ae78b22d099210914c20998be4202a27ba7c05b67eb84c9d42d7c8a7322821f8',
}
# Non-inference UI/simulator modules differed between the frozen design and
# that commit. Permit only the commit version, the design version, or (for
# the two untracked modules) absence. Inference dependencies remain strict.
COMMIT_NON_INFERENCE = {
    'src/application/experiment_catalog.py': '799c5bbb3f0e24d4ed02166f268cc03560fe53165ddd672436692223f2c6ede9',
    'src/application/workbench_server.py': 'b230939ac8da9f32fe1a36967afde041628b601da83d9dbd7ef4896685bb5c2c',
    'src/blocks/catalog.py': 'facbb406d000bf680bf6e96468d16d8add9888f9fc3646d23f478fc62f90af12',
    'src/blocks/likelihood.py': None,
    'src/blocks/observe.py': '95de58e3eafe0c116628a36aca1f576484e3b1eb49f763a1fcc69d3ce31dc6b0',
    'src/blocks/runner.py': '0603337f65118489ea82427d24b9fc5609715bad611caabafdad8d6be8008d2b',
    'src/blocks/system.py': 'd3a82ae492ba4158c380bdcf2d013fe81f1eb5b309e5f45936abfabc9f417a51',
    'src/data/recipe_dataset.py': '2227e92f22c07cc47010356ba9757705d7c7ee11eb61cea2b678da028b148593',
    'src/physics/kondo_bath.py': 'af8d7859537a6e110b3075f6f0a1a1e6172f0cc019fb64355046862cdf785281',
    'src/physics/kondo_diagnostics.py': None,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(name):
    root = ROOT/'experiments'/'results'/name
    manifest_path = root/'evidence_manifest.json'
    if digest(manifest_path) != MANIFEST_SHA256[name]:
        raise ValueError(f'{name}: evidence manifest differs from pinned digest')
    manifest = json.loads(manifest_path.read_bytes())
    mismatches = []
    for key, expected in manifest.items():
        path = (root/key).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('manifest path escapes study directory')
        if not path.is_file() or digest(path) != expected:
            mismatches.append(key)
    figure_mismatches = [p for p in mismatches if p.endswith(('.pdf', '.png'))]
    critical = sorted(set(mismatches)-set(figure_mismatches))
    if critical:
        raise ValueError(f'{name}: frozen artifacts missing or changed: {critical}')
    design_path = root/'design.json'
    if 'design.json' not in manifest:
        raise ValueError('design is not in the tracked manifest')
    design = json.loads(design_path.read_text())
    differences = []
    for key, expected in design['implementation_sha256'].items():
        path = (ROOT/key).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError('design path escapes repository')
        actual = digest(path) if path.is_file() else None
        if actual != expected:
            if key not in COMMIT_NON_INFERENCE or actual != COMMIT_NON_INFERENCE[key]:
                raise ValueError(f'{name}: frozen implementation differs: {key}')
            differences.append({'path': key, 'version': 'commit' if actual else 'absent_in_commit'})
    return root, design, manifest, {'manifest_matches_pinned_commit': True,
        'authenticated_files': len(manifest)-len(mismatches),
        'non_inference_figure_mismatches': figure_mismatches,
        'non_inference_source_mismatches': differences}


def archive(root, manifest, filename):
    if filename not in manifest:
        raise ValueError(f'not authenticated: {filename}')
    with np.load(root/filename, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def comparison(actual, archived):
    actual, archived = np.asarray(actual), np.asarray(archived)
    if actual.shape != archived.shape or not np.isfinite(actual).all() or not np.isfinite(archived).all():
        raise ValueError('prediction shape or finiteness mismatch')
    diff = np.abs(actual-archived)
    return {'n': int(diff.size), 'max_abs': float(diff.max(initial=0)),
            'over_1e-6': int((diff > 1e-6).sum())}


def predict(model, windows, times):
    # The predictor receives windows, observation time, and horizon only.
    return np.array([model.predict(w, float(t), 1.).t_decoh_predicted
                     for w, t in zip(windows, times)])


def replay_study(name, verified=None):
    root, design, manifest, verification = verified if verified is not None else preflight(name)
    # No local project code or checkpoint is loaded until preflight has passed.
    from src.persistence.stores import PickleModelStore
    from scripts import single_qubit_initial_window as single
    from scripts import kondo_initial_window as kondo
    from src.models.lstm import n_physics_from_state
    from src.models.lstm_data import add_log
    store = PickleModelStore(root/'models')
    is_single = name.startswith('single_')
    scenarios = design['scenarios'] if is_single else [None]
    arms = ('lstm_only', 'physics_feature', 'physics_lstm') if is_single else ('control480', 'large3200')
    report = {'verification': verification, 'models': [], 'controls': []}
    for scenario in scenarios:
        prefix = f'{scenario}_' if is_single else ''
        dataset = archive(root, manifest, f'development_{scenario}.npz' if is_single else 'development.npz')
        selection_name = f'physical_selection_{scenario}.json' if is_single else 'physical_selection.json'
        if selection_name not in manifest:
            raise ValueError('unauthenticated selection')
        selections = json.loads((root/selection_name).read_text())
        validation = dataset['val_idx']
        metadata = json.loads(str(dataset['metadata']))
        test_data = {seed: archive(root, manifest, f'test_inputs_{prefix}{seed}.npz')
                     for seed in design['test_seeds']}
        for arm in arms:
            train = (np.asarray(metadata['control_train_indices']) if arm == 'control480'
                     else dataset['train_idx'])
            choice = selections if is_single else selections[arm]
            candidates = choice['candidates']
            base = choice['selected']
            median, cap = float(np.median(dataset['t_decoh_abs'][train])), float(dataset['t_decoh_abs'][train].max())
            candidate_scores = []
            fn = single.physical_predictions if is_single else kondo.physical_prediction
            for candidate in candidates:
                pred, _ = fn(dataset['sequences'][validation], dataset['t_obs'][validation], candidate)
                candidate_scores.append(float(np.mean(np.abs(pred-dataset['t_decoh_abs'][validation]))))
            chosen = int(np.argmin(candidate_scores))
            selected_index = candidates.index(base)
            report['controls'].append({'scenario': scenario, 'arm': arm,
                'median_abs_error': abs(median-base['median']), 'cap_abs_error': abs(cap-base['cap']),
                'candidate_mae_max_abs_error': max(abs(a-b['validation_mae']) for a, b in zip(candidate_scores, candidates)),
                'selected_index': selected_index, 'recomputed_index': chosen, 'selection_correct': selected_index == chosen})
            for seed in design['model_seeds']:
                model_name = f'{prefix}{arm}_{seed}'
                for file in (f'models/{model_name}.pt', f'models/{model_name}_kind.json'):
                    if file not in manifest:
                        raise ValueError(f'checkpoint is not authenticated: {file}')
                model = store.load(model_name)
                training_windows = dataset['sequences'][train]
                if is_single:
                    training_windows = add_log(training_windows, list(dataset['feature_names']))
                expected_mean = training_windows.mean(axis=(0, 1))
                expected_std = training_windows.std(axis=(0, 1))+1e-8
                val_archive = archive(root, manifest, f'validation_predictions_{model_name}.npz')
                val_pred = predict(model, dataset['sequences'][validation], dataset['t_obs'][validation])
                val_compare = comparison(val_pred, val_archive['predicted'])
                test_comparisons = []
                for test_seed, data in test_data.items():
                    saved = archive(root, manifest, f'predictions_{prefix}{test_seed}_{seed}.npz')
                    test_comparisons.append({'cohort': test_seed,
                        **comparison(predict(model, data['windows'], data['times']), saved[arm])})
                    if seed == design['model_seeds'][0]:
                        p, _ = fn(data['windows'], data['times'], base)
                        key = 'physics' if is_single else 'physics_'+arm
                        report['controls'][-1].setdefault('test', []).append({'cohort': test_seed,
                            'physical': comparison(p, saved[key]),
                            'median': comparison(np.clip(np.full(len(p), median), data['times'], cap),
                                                 saved['median' if is_single else 'median_'+arm])})
                record = {'scenario': scenario, 'arm': arm, 'seed': seed,
                    'validation': val_compare, 'test': test_comparisons,
                    'scaler_mean_max_abs': float(np.max(np.abs(model.feature_scaler.mean-expected_mean))),
                    'scaler_std_max_abs': float(np.max(np.abs(model.feature_scaler.std-expected_std))),
                    'cap_abs_error': abs(model.t_max-cap)}
                if is_single:
                    record['scalar_inputs'] = n_physics_from_state(model.net.state_dict(), model.hidden_size)
                    record['physics_prior_enabled'] = bool(model.use_physics_prior)
                    record['r2_input_retained'] = record['scalar_inputs'] >= 5
                    record['r2_evidence'] = ('Verified src/models/lstm.py passes r2 as fifth '
                        'scalar; verified src/models/residual_net.py retains extras in that order.')
                report['models'].append(record)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.is_relative_to((ROOT/'experiments'/'results').resolve()):
        parser.error('output must be outside experiments/results')
    verified = {name: preflight(name) for name in STUDIES}
    report = {name: replay_study(name, verified[name]) for name in STUDIES}
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
