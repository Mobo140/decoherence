import dataclasses
from types import SimpleNamespace

import numpy as np

from scripts import kondo_schedule_check as study
from tests import support


def test_clock_controls_cannot_fit_validation_or_test_labels():
    ds = support.toy_dataset()
    expected = study.fit_controls(ds)
    outside = np.ones(len(ds.sequences), dtype=bool)
    outside[ds.train_idx] = False
    absolute, remaining, time = [x.copy() for x in
                                 (ds.t_decoh_abs, ds.remaining_time, ds.t_obs)]
    absolute[outside] = remaining[outside] = time[outside] = np.nan
    poisoned = dataclasses.replace(ds, t_decoh_abs=absolute, remaining_time=remaining, t_obs=time)
    assert study.fit_controls(poisoned) == expected


def test_all_scheduled_rows_survive_early_events_and_censoring(tmp_path, monkeypatch):
    design = dict(n_trajectories=2, physical_seeds=[7],
                  schedule=dict(times=[3., 5.], window_length=2))
    monkeypatch.setattr(study, 'read_design', lambda _: design)
    monkeypatch.setattr(study, 'load_recipe', lambda _: None)
    observed = SimpleNamespace(times=np.arange(8.),
        series={name: np.arange(8.)/10 for name in study.PAULI_NAMES})
    runs = [SimpleNamespace(index=0, observations=observed,
                            target=SimpleNamespace(time=1., censored=False), diagnostics=None),
            SimpleNamespace(index=1, observations=observed,
                            target=SimpleNamespace(time=7., censored=True), diagnostics=None)]

    def generate(recipe, count, seed, cache_dir, keep_states, indices):
        assert cache_dir is None and not keep_states
        assert list(indices) == [0, 1]
        return runs

    monkeypatch.setattr(study.runner, 'run', generate)
    study.generate(tmp_path)
    data = study.load_cohort(tmp_path, 7, design)
    assert data['windows'].shape == (4, 2, 15)
    np.testing.assert_array_equal(data['trajectory_id'], [0, 0, 1, 1])
    np.testing.assert_array_equal(data['times'], [3., 5., 3., 5.])
    np.testing.assert_array_equal(data['censored'], [False, False, True, True])
    np.testing.assert_array_equal(data['windows'][0], data['windows'][2])
    runs[0].target.time = 6.
    runs[1].target.censored = False
    # A resumed generation does not inspect new labels or silently rewrite windows.
    study.generate(tmp_path)
    repeated = study.load_cohort(tmp_path, 7, design)
    np.testing.assert_array_equal(data['windows'], repeated['windows'])
