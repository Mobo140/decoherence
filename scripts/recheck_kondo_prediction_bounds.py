"""Audit and uniformly repair inference bounds without changing trained weights.

Preserves original outputs, proves validation selection is unaffected, and
requires new predictions to equal max(original prediction, observation time).
Then the original study runner recalculates metrics and paired intervals.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from scripts import kondo_loss_comparison as study
from src.data.archives import development_only, load_dataset
from src.evaluation.backtest import predict_windows, test_indices
from src.persistence.json_io import write_json
from src.persistence.stores import PickleModelStore


def audit(root: Path):
    if (root / 'inference_revision.json').exists():
        raise FileExistsError('Inference revision already exists.')
    p=json.loads((root/'protocol.json').read_text())
    selection=json.loads((root/'selection.json').read_text())
    if selection['protocol_sha256'] != study.digest(root/'protocol.json'):
        raise ValueError('Validation selection must remain unchanged.')
    changed={path for path,h in p['implementation_sha256'].items() if study.digest(path)!=h}
    if changed != {'src/models/transformer.py','scripts/kondo_loss_comparison.py'}:
        raise ValueError(f'Unexpected changes to frozen implementation: {changed}')
    rows=[]
    for seed in p['development_seeds']:
        base=root/str(seed)
        ds=development_only(load_dataset(Path(p['source'])/str(seed)/'dataset.npz'))
        test=load_dataset(base/'fresh_test.npz');idx=test_indices(test)
        old=np.load(base/'test_predictions.npz',allow_pickle=False)
        store=PickleModelStore(base/'models')
        for arm in study.ARMS:
            model=store.load(arm)
            validation,_=predict_windows(model,ds,ds.val_idx)
            np.testing.assert_array_equal(validation,np.load(base/f'validation_{arm}.npz')['predicted'])
            predicted,_=predict_windows(model,test,idx)
            np.testing.assert_array_equal(predicted,np.maximum(old[arm],old['t_obs']))
            rows.append(dict(seed=seed,arm=arm,n_changed=int(np.sum(predicted!=old[arm])),
                             validation_identical=True))
        old.close()
    archive=root/'original_inference'
    archive.mkdir()
    shutil.move(root/'results.json',archive/'results.json')
    for seed in p['development_seeds']:
        dest=archive/str(seed);dest.mkdir()
        for name in ('test.json','test_predictions.npz'):
            shutil.move(root/str(seed)/name,dest/name)
    write_json(root/'inference_revision.json',dict(
        protocol_sha256=study.digest(root/'protocol.json'),
        implementation_sha256={path:study.digest(path) for path in p['implementation_sha256']},
        audit_tool_sha256=study.digest(__file__), validation_and_changes=rows,
        correction='prediction >= observation time; upper training cap is relaxed to observation time only when necessary',
        selection_unchanged=True, weights_unchanged=True))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    audit(args.root)


if __name__ == '__main__':
    main()
