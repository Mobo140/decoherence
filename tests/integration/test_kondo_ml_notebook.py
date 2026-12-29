"""The Kondo constructor executes common public stages without writing results."""
import json
from pathlib import Path
import pytest
from tests import support

ROOT=Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_kondo_notebook_executes_public_pipeline_and_preserves_groups(monkeypatch):
    monkeypatch.chdir(ROOT)
    before=support.snapshot_protected_dirs()
    ns={'__name__':'notebook'}
    notebook=json.loads((ROOT/'notebooks/kondo_ml_constructor.ipynb').read_text())
    for i,c in enumerate(notebook['cells']):
        if c['cell_type']=='code':exec(compile(''.join(c['source']),f'<kondo cell {i}>','exec'),ns)
    assert ns['selection']['selected']=='reference'
    assert ns['model'].is_trained
    assert ns['dataset'].context=={}
    assert support.snapshot_protected_dirs()==before
