import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dimer_preparation_study as study


def settings():
    return {'large3200':{'median':70.,'cap':200.},'control480':{'median':60.,'cap':180.}}


def make_rows():
    n = 3
    truth = np.array([[10.,10.],[60.,60.],[800.,800.]])
    censored = np.zeros((n,2),bool)
    censored[2] = True
    defined = np.ones((n,2),bool)
    counts = np.full((n,2,20,9,4),250,dtype=np.uint16)
    success = np.ones((n,2),bool)
    data = {'case_id':np.arange(n), 'parameters':np.tile([.8,0.,.5,.1,1.],(n,1)),
            'counts':counts, 'window':np.zeros((n,2,20,15),np.float32),
            'continuous':truth, 'continuous_censored':censored, 'continuous_defined':defined,
            'continuous_early':defined & ~censored & (truth<=20),
            'window_fit':np.full((n,2),60.),'window_fit_raw':np.full((n,2),60.),
            'fit_raw':np.full((n,2),60.),'physics_large':np.full((n,2),55.),
            'median_large':np.full((n,2),70.),'large3200':np.tile([40.,60.,80.],(n,2,1)),
            'control480':np.full((n,2,3),60.),
            'prep_capped':np.full((n,2),50.),'prep_raw':np.full((n,2),50.),
            'prep_threshold':np.full((n,2),50.), 'prep_epsilon':np.full((n,2),.1)}
    for prefix in ('fit','prep'):
        data[f'{prefix}_success'] = success.copy()
        data[f'{prefix}_fallback'] = ~success
        data[f'{prefix}_J'] = np.full((n,2),.8)
        data[f'{prefix}_k'] = np.full((n,2),.5)
        data[f'{prefix}_status'] = np.full((n,2),'converged')
        data[f'{prefix}_iterations'] = np.ones((n,2),int)
        data[f'{prefix}_retries'] = np.zeros((n,2),int)
        data[f'{prefix}_seconds'] = np.ones((n,2))
    return data


def test_paired_input_counts_and_label_invariance():
    data = make_rows()
    study.check_input(data,3)
    data['continuous'][0,1] += .1
    with pytest.raises(ValueError,match='invariance'):
        study.check_input(data,3)


def test_fit_window_only_fallback_and_cap():
    fit = SimpleNamespace(J=.8,k=.5,impurity=.1,threshold=300.,objective=.1,
                          signal_strength=.3,status='converged',iterations=3,retries=0,success=True)
    window = np.zeros((20,15),np.float32)
    seen = []
    result = study.preparation_fit(window,70.,200.,fitter=lambda x: (seen.append(x),fit)[1])
    assert result['raw'] == 300 and result['capped'] == 200 and result['epsilon'] == .1
    assert len(seen) == 1 and np.array_equal(seen[0],window) and not np.shares_memory(seen[0],window)
    def failure(_):
        raise ValueError('bad')
    result = study.preparation_fit(window,70.,200.,fitter=failure)
    assert result['fallback'] and result['capped'] == result['raw'] == 70.


def test_flat_inference_never_passes_arm_or_labels(monkeypatch):
    seen = []
    def old(windows,frozen):
        seen.append(windows.shape)
        return {'window_fit':np.full(len(windows),60.)}
    def new(window,median,cap):
        assert window.shape == (20,15)
        return {'J':.8,'k':.5,'epsilon':.1,'threshold':50.,'objective':0.,
                'signal_strength':1.,'status':'converged','iterations':1,'retries':0,
                'success':True,'fallback':False,'raw':50.,'capped':50.,'seconds':0.}
    monkeypatch.setattr(study.challenge,'infer_windows',old)
    monkeypatch.setattr(study,'preparation_fit',new)
    result = study.infer_only_windows(np.zeros((3,2,20,15),np.float32),{'settings':settings()})
    assert seen == [(6,20,15)]
    assert result['prep_epsilon'].shape == (3,2)


def test_joint_mask_and_paired_contrasts_include_early_not_censored():
    data = make_rows()
    study.check_input(data,3)
    study.check_forecasts(data,settings())
    report = study.metrics({123:data})
    assert report['coverage']['123']['paired_n'] == 2
    assert report['coverage']['123']['early_by_arm'] == [1,1]
    assert report['aggregate']['impure']['network_individual_mean']['mae'] != report['aggregate']['impure']['network_ensemble']['mae']
    assert report['paired']['impure_minus_nominal_change_in_nuisance_minus_pure']['estimate'] == 0
    data['prep_fallback'][0,0] = True
    with pytest.raises(ValueError,match='flags'):
        study.check_forecasts(data,settings())


def test_output_protection_and_no_overwrite(tmp_path):
    study.safe_out(tmp_path/'new')
    with pytest.raises(FileExistsError):
        study.safe_out(tmp_path/'new')
    with pytest.raises(ValueError,match='legacy results'):
        study.safe_out(study.ROOT/'experiments/results/kondo_initial_size_20261213/new')


def test_read_only_verify_recomputes_summary_without_models(tmp_path, monkeypatch):
    monkeypatch.setitem(study.SEEDS,'pilot',(152721,))
    monkeypatch.setitem(study.N_PER_SEED,'pilot',3)
    monkeypatch.setattr(study,'SOURCES',())
    monkeypatch.setattr(study,'check_bath',lambda _: None)
    monkeypatch.setattr(study,'check_frozen_metadata',lambda _: None)
    pilot = tmp_path/'old'
    pilot.mkdir()
    monkeypatch.setattr(study,'E_PILOT',pilot)
    data = make_rows()
    source = {'case_id':data['case_id'],'parameters':data['parameters']}
    for key in ('counts','window','continuous','continuous_censored','continuous_defined','continuous_early'):
        source[key] = np.concatenate((data[key],data[key][:,:1]),axis=1)
    np.savez_compressed(pilot/'seed_152721.npz',**source)
    (pilot/'manifest.json').write_text(json.dumps({'source_sha256':{},'checkpoint_sha256':{}}))
    out = tmp_path/'result'
    out.mkdir()
    np.savez_compressed(out/'seed_152721.npz',**data)
    (out/'summary.json').write_text(json.dumps(study.metrics({152721:data})))
    manifest = {'schema':'dimer_preparation_study_v1','phase':'pilot','seeds':[152721],
                'n_per_seed':3,'arms':['nominal','impure'],'bootstrap_seed':152779,
                'bootstrap_resamples':5000,'source_sha256':{},'settings':settings(),
                'pilot_provenance':{'pilot_manifest_sha256':study.digest(pilot/'manifest.json'),
                                    'pilot_raw_sha256':{'seed_152721.npz':study.digest(pilot/'seed_152721.npz')}},
                'raw_sha256':{'seed_152721.npz':study.digest(out/'seed_152721.npz')},
                'summary_sha256':study.digest(out/'summary.json')}
    (out/'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(study,'fit_preparation',lambda *_: pytest.fail('must not refit'))
    assert study.verify(out)['status'] == 'verified'
    report = json.loads((out/'summary.json').read_text())
    report['aggregate']['impure']['pure']['mae'] += 1
    (out/'summary.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='summary hash'):
        study.verify(out)
