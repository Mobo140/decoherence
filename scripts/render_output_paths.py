"""Shared output-path checks for publication renderers."""
from __future__ import annotations

from pathlib import Path
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def require_external_temporary(out, *, root=None):
    """Require a real temporary path outside the project, resolving symlinks."""
    target = Path(out).resolve()
    project = Path(root if root is not None else PROJECT_ROOT).resolve()
    temporary_roots = (Path(tempfile.gettempdir()).resolve(), Path('/tmp').resolve())
    if target.is_relative_to(project) or not any(target.is_relative_to(p) for p in temporary_roots):
        raise ValueError('output must be in a temporary directory outside the project')


def require_temporary_or_paper(out, *, preview, root=None):
    """Permit external temporary exports and, for PDF only, project paper paths."""
    project = Path(root if root is not None else PROJECT_ROOT).resolve()
    target = Path(out).resolve()
    paper = (project/'paper').resolve()
    if not preview and paper.is_relative_to(project) and target.is_relative_to(paper):
        return
    require_external_temporary(target, root=project)
