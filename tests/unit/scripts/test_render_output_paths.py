from pathlib import Path

import pytest

from scripts import render_output_paths as paths
from scripts import render_fixed_comparisons as fixed
from scripts import render_dimer_adaptive as adaptive
from scripts import render_dimer_assumptions as assumptions
from scripts import render_dimer_calibration as calibration
from scripts import render_dimer_readout as readout
from scripts import render_preparation_readout as preparation


def test_temporary_project_and_symlinks_are_checked_by_real_path(tmp_path):
    project = tmp_path/'project'
    project.mkdir()
    external = tmp_path/'external'
    external.mkdir()
    alias_into_project = tmp_path/'project_alias'
    alias_into_project.symlink_to(project, target_is_directory=True)
    alias_outside_project = project/'external_alias'
    alias_outside_project.symlink_to(external, target_is_directory=True)

    for target in (project/'preview', alias_into_project/'preview'):
        with pytest.raises(ValueError, match='temporary directory outside the project'):
            paths.require_external_temporary(target, root=project)
    paths.require_external_temporary(external/'preview', root=project)
    paths.require_external_temporary(alias_outside_project/'preview', root=project)
    with pytest.raises(ValueError, match='temporary directory outside the project'):
        paths.require_external_temporary(Path('/not-a-temporary-location')/'preview', root=project)


def test_every_renderer_rejects_preview_inside_tmp_project(tmp_path, monkeypatch):
    project = tmp_path/'project'
    project.mkdir()
    alias = tmp_path/'alias'
    alias.symlink_to(project, target_is_directory=True)
    monkeypatch.setattr(paths, 'PROJECT_ROOT', project)
    monkeypatch.setattr(fixed, 'ROOT', project)
    for target in (project/'preview', alias/'preview'):
        calls = (
            lambda: fixed.render(target, preview=True),
            lambda: adaptive.render(tmp_path, 'pilot', target, preview=True),
            lambda: assumptions.render(tmp_path/'input', target, preview=True),
            lambda: calibration.render(tmp_path/'input', target, preview=True),
            lambda: readout.render(tmp_path/'input', tmp_path/'theory.json', target, 'final', preview=True),
            lambda: preparation.render(tmp_path/'input', target, preview=True),
        )
        for call in calls:
            with pytest.raises(ValueError, match='temporary directory outside the project'):
                call()
    assert not (project/'preview').exists()


def test_nonpreview_pdf_output_under_paper_remains_allowed(tmp_path, monkeypatch):
    project = tmp_path/'project'
    paper = project/'paper'
    paper.mkdir(parents=True)
    monkeypatch.setattr(paths, 'PROJECT_ROOT', project)
    monkeypatch.setattr(calibration, 'calibration_data', lambda _: {})
    monkeypatch.setattr(calibration, 'preparation_data', lambda _: {})
    monkeypatch.setattr(calibration, 'plot_calibration', lambda *args: None)
    monkeypatch.setattr(calibration, 'plot_preparation', lambda *args: None)
    calibration.render(tmp_path/'input', paper/'calibration', preview=False)
    monkeypatch.setattr(preparation, 'analyze', lambda _: {})
    monkeypatch.setattr(preparation, 'plot', lambda *args: None)
    preparation.render(tmp_path/'input', paper/'readout', preview=False)
    assert (paper/'calibration').is_dir() and (paper/'readout').is_dir()
    with pytest.raises(ValueError, match='temporary directory outside the project'):
        paths.require_temporary_or_paper(paper/'preview', preview=True, root=project)
