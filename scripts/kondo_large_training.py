"""Resumable, bounded-memory dataset construction and ordinary Transformer training."""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src import pipeline, studies
from src.blocks import runner
from src.blocks.cli import load_recipe, save_dataset
from src.data.archives import load_dataset
from src.data.recipe_streaming import concatenate, split_plan, take_rows, window_chunk
from src.persistence.json_io import write_json

ROOT = Path('experiments/results/kondo_large_training_20261213')
SEEDS = (20261220, 20261221, 20261222)


def atomic_dataset(path, ds, metadata):
    temporary = path.with_name(path.stem + '.partial.npz')
    save_dataset(temporary, ds, metadata)
    temporary.replace(path)


def read_data_protocol(root):
    p = json.loads((root / 'data_protocol.json').read_text())
    for path, digest in p['implementation_sha256'].items():
        if studies.digest(path) != digest:
            raise ValueError(f'Generator changed after freeze: {path}')
    if studies.digest(root / 'recipe.json') != p['recipe_sha256']:
        raise ValueError('Recipe changed after freeze.')
    return p


def initialize(root, n, chunk_size, workers):
    if root.exists():
        raise FileExistsError('Use a new output directory for a new protocol.')
    root.mkdir(parents=True)
    recipe = json.loads(Path('static/recipes/kondo_xxz_ml.json').read_text())
    recipe['observe'][0]['params']['reconstruct'] = False
    write_json(root / 'recipe.json', recipe)
    spec = pipeline.RecipeDataSpec(str(root / 'recipe.json'), n_trajectories=n,
                                   train_ratio=.8, val_ratio=.1)
    files = ['src/blocks/runner.py', 'src/blocks/observe.py', 'src/data/recipe_streaming.py',
             'src/data/recipe_dataset.py', 'src/data/windows.py', 'src/physics/kondo_bath.py', __file__]
    write_json(root / 'data_protocol.json', dict(data_spec=dataclasses.asdict(spec), seed=20261310,
        chunk_size=chunk_size, workers=workers, minimum_free_bytes=5 * 1024**3,
        recipe_sha256=studies.digest(root / 'recipe.json'),
        implementation_sha256={f: studies.digest(f) for f in files},
        window_rng='SeedSequence(seed, spawn_key=(2,1,trajectory_id))',
        split_rng='SeedSequence(seed, spawn_key=(2,0)); whole trajectories',
        note='One physical ensemble and fixed split, three model-training seeds; no claim of three independent datasets.'))
    write_json(root / 'split_plan.json', dict(enumerate(split_plan(spec, 20261310))))


def generate(root, worker):
    p = read_data_protocol(root)
    if not 0 <= worker < p['workers']:
        raise ValueError('Worker index outside protocol.')
    spec = pipeline.RecipeDataSpec(**p['data_spec'])
    recipe = load_recipe(Path(spec.recipe))
    out = root / 'chunks'; out.mkdir(exist_ok=True)
    fingerprint = studies.digest(root / 'data_protocol.json')
    for start in range(worker * p['chunk_size'], spec.n_trajectories, p['chunk_size'] * p['workers']):
        stop = min(start + p['chunk_size'], spec.n_trajectories)
        path = out / f'{start:06d}.npz'; receipt = out / f'{start:06d}.json'
        if path.exists() and receipt.exists():
            previous = json.loads(receipt.read_text())
            if previous['protocol_sha256'] != fingerprint or previous['dataset_sha256'] != studies.digest(path):
                raise ValueError('A saved generation chunk is inconsistent.')
            continue
        if shutil.disk_usage(root).free < p['minimum_free_bytes']:
            raise RuntimeError('Less than 5 GiB free; completed chunks are saved. Free space and resume.')
        started = perf_counter()
        runs = runner.run(recipe, spec.n_trajectories, p['seed'], indices=range(start, stop))
        ds, audit = window_chunk(spec, runs, p['seed'])
        atomic_dataset(path, ds, dict(protocol_sha256=fingerprint, start=start, stop=stop))
        write_json(receipt, dict(protocol_sha256=fingerprint, dataset_sha256=studies.digest(path),
                                elapsed_seconds=perf_counter()-started, trajectories=audit))
        print(json.dumps(dict(worker=worker, start=start, stop=stop, windows=len(ds.sequences),
                             seconds=round(perf_counter()-started, 2))), flush=True)
        del runs, ds, audit


def assemble(root):
    p = read_data_protocol(root); n = p['data_spec']['n_trajectories']
    output = root / 'dataset.npz'
    if output.exists():
        raise FileExistsError('Dataset already assembled.')
    pieces, audit = [], []
    for start in range(0, n, p['chunk_size']):
        path = root / 'chunks' / f'{start:06d}.npz'
        r = json.loads(path.with_suffix('.json').read_text())
        if (r['protocol_sha256'] != studies.digest(root / 'data_protocol.json')
                or r['dataset_sha256'] != studies.digest(path)):
            raise ValueError('Chunk checksum mismatch.')
        pieces.append(load_dataset(path)); audit += r['trajectories']
    if sorted(r['trajectory_id'] for r in audit) != list(range(n)):
        raise ValueError('Missing or duplicated physical trajectories.')
    ds = concatenate(pieces, dict(source_seed=p['seed'], dt=1., n_generated=n))
    hidden = {'purity', 'coherence_l1', 'J', 'kF_d', 'ou_s', 'ou_tau'}
    if ds.context or hidden.intersection(ds.feature_names) or ds.sequences.shape[1:] != (20, 15):
        raise ValueError('Measured-window feature contract changed.')
    groups = [set(ds.trajectory_id[idx]) for idx in (ds.train_idx, ds.val_idx, ds.test_idx)]
    if any(not x for x in groups) or any(groups[i] & groups[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('Need nonempty trajectory-disjoint splits.')
    atomic_dataset(output, ds, {})
    atomic_dataset(root / 'heldout.npz', take_rows(ds, ds.test_idx, test_only=True), {})
    write_json(root / 'dataset_audit.json', dict(trajectories=audit,
        eligible_trajectories={k:len(g) for k,g in zip(('train','val','test'),groups)},
        windows={k:len(getattr(ds,k+'_idx')) for k in ('train','val','test')},
        dataset_sha256=studies.digest(output)))


def prepare(root):
    p = read_data_protocol(root)
    data = root / 'dataset.npz'
    common = (('d_model',32),('n_heads',2),('n_layers',1),('dim_ff',64),('dropout',0.),('risk_weight',0.))
    configs = {arm:pipeline.ExperimentConfig(pipeline.ArchiveDataSpec(''), 'transformer',
                   model_overrides=common, epochs=100, train_trajectories=size)
               for arm,size in (('control560',560),('large',None))}
    files = ['src/studies.py','src/pipeline.py','src/models/transformer.py','src/training/loop.py',
             'src/training/targets.py','src/data/archives.py',__file__]
    studies.initialize(root/'study', source={s:data for s in SEEDS},
        data_spec=pipeline.RecipeDataSpec(str(root/'recipe.json')),
        configs=configs, test_seeds={s:p['seed'] for s in SEEDS}, baseline='control560',
        test_source={s:root/'heldout.npz' for s in SEEDS}, implementation=files)
    write_json(root/'study'/'design.json',dict(
        statement='All model seeds share ONE physical ensemble and ONE held-out set.',
        dispersion='Across seeds: training initialization and control-subset variation, not independent test ensembles.',
        bootstrap='2000 whole-trajectory resamples, conditional on fitted models, no multiplicity correction.',
        comparison='Same architecture and 100-epoch ceilings; larger data entails more gradient updates.'))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=('init','generate','assemble','prepare','fit','freeze','test','summarize'))
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--n',type=int,default=4000)
    parser.add_argument('--chunk-size',type=int,default=20)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    args=parser.parse_args();torch.set_num_threads(1)
    if args.n<20 or args.chunk_size<1 or args.workers<1:parser.error('Invalid generation budget.')
    if args.stage=='init':initialize(args.out,args.n,args.chunk_size,args.workers)
    elif args.stage=='generate':generate(args.out,args.worker)
    elif args.stage=='assemble':assemble(args.out)
    elif args.stage=='prepare':prepare(args.out)
    elif args.stage in ('fit','test'):(studies.fit if args.stage=='fit' else studies.evaluate)(args.out/'study',args.seed)
    elif args.stage=='freeze':studies.freeze(args.out/'study')
    else:print(studies.summarize(args.out/'study'))


if __name__=='__main__':main()
