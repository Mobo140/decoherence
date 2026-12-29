"""Fixed-budget depth recurrence and convolution controls on identical Kondo windows."""
from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch

from src import pipeline, studies
from src.persistence.json_io import write_json

SEEDS = (20261220, 20261221, 20261222)
DEFAULT_ROOT = Path('experiments/results/kondo_architecture_comparison_20261213')


def configurations():
    """Six architectures, two learning rates each; no test-driven tuning."""
    data = pipeline.ArchiveDataSpec('')
    common = dict(d_model=32, n_heads=2, n_layers=1, dim_ff=64,
                  dropout=0., risk_weight=0.)
    definitions = {
        'transformer1': ('transformer', {}),
        'untied2': ('window_encoder', dict(encoder_kind='untied', passes=2)),
        'untied4': ('window_encoder', dict(encoder_kind='untied', passes=4)),
        'loop2': ('window_encoder', dict(encoder_kind='looped', passes=2)),
        'loop4': ('window_encoder', dict(encoder_kind='looped', passes=4)),
        'tcn': ('window_encoder', dict(encoder_kind='tcn', passes=1, dim_ff=32)),
    }
    configs, groups = {}, {}
    for family, (alias, extra) in definitions.items():
        groups[family] = []
        for label, rate in (('lr1e3', .001), ('lr3e4', .0003)):
            arm = family + '_' + label
            groups[family].append(arm)
            configs[arm] = pipeline.ExperimentConfig(
                data, alias, model_overrides=tuple((common | extra).items()),
                epochs=100, learning_rate=rate)
    return configs, groups


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=('init', 'fit', 'freeze', 'test', 'summarize', 'benchmark'))
    parser.add_argument('--out', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument('--family', choices=tuple(configurations()[1]), default='transformer1')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == 'init':
        configs, groups = configurations()
        studies.initialize(
            args.out,
            source={s: Path(f'experiments/results/kondo_learning_curve_20261212/{s}/dataset.npz')
                    for s in SEEDS},
            data_spec=pipeline.RecipeDataSpec('static/recipes/kondo_xxz_ml.json', n_trajectories=120),
            configs=configs, test_seeds=dict(zip(SEEDS, (20261270, 20261271, 20261272))),
            implementation=['src/studies.py', 'src/pipeline.py', 'src/models/transformer.py',
                            'src/models/window_encoders.py', 'src/training/targets.py',
                            'src/training/loop.py', 'src/evaluation/efficiency.py',
                            'src/models/registry.py', 'src/persistence/stores.py',
                            'src/physics/kondo_bath.py', 'src/blocks/runner.py',
                            'src/blocks/system.py', 'src/blocks/observe.py',
                            'src/data/recipe_dataset.py', __file__],
            baseline='transformer1_lr1e3', comparison_groups=groups)
        write_json(args.out / 'environment.json', dict(
            python=platform.python_version(), system=platform.platform(), machine=platform.machine(),
            packages={p: version(p) for p in ('torch', 'numpy', 'scipy', 'pandas', 'qutip')},
            torch_threads=1, metric='window-weighted MAE in original time units',
            useful_effect='proposed: >=10% lower mean MAE than validation-tuned one-layer control',
            interpretation='pilot; paired intervals conditional on trained models, no multiplicity correction'))
    elif args.stage in ('fit', 'test'):
        (studies.fit if args.stage == 'fit' else studies.evaluate)(args.out, args.seed)
    elif args.stage == 'freeze':
        studies.freeze(args.out)
    elif args.stage == 'benchmark':
        from src.evaluation.efficiency import benchmark_window_predictor
        from src.persistence.stores import PickleModelStore
        studies.read(args.out)
        selected = json.loads((args.out / 'selection.json').read_text())
        arm = selected['selected_by_group'][args.family]
        path = args.out / str(args.seed) / f'benchmark_{args.family}.json'
        if path.exists():
            raise FileExistsError('Benchmark already completed.')
        ds = studies.development(args.out, args.seed)
        model = PickleModelStore(args.out / str(args.seed) / 'models').load(arm)
        result = benchmark_window_predictor(model, ds.sequences[ds.val_idx], ds.t_obs[ds.val_idx])
        write_json(path, dict(seed=args.seed, family=args.family, arm=arm, **result))
    else:
        print(studies.summarize(args.out))


if __name__ == '__main__':
    main()
