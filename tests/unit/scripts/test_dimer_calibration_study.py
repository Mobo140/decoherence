import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import dimer_calibration_study as study
from src.evaluation.dimer_calibration import Calibrator, SelectedPrior


def test_fitter_gets_only_measured_window():
    seen = []
    def fit(window):
        seen.append(window.copy())
        return SimpleNamespace(J=.8,k=.5,initial_state_energy=np.ones(4)/2,threshold=50.,
                               success=True,status='converged',iterations=3,retries=0)
    window = np.zeros((20,15),np.float32)
    result = study.fit_one(window,fitter=fit)
    assert result['fit_success'] and result['fit_raw'] == 50
    assert len(seen) == 1 and np.array_equal(seen[0],window)
    assert not np.shares_memory(seen[0],window)


def test_development_split_rejects_censored_and_wrong_sizes():
    data = {'split':np.array(['train']*480+['validation']*120),
            'truth':np.full(600,60.),'censored':np.zeros(600,bool)}
    train,val = study.check_development(data,'pilot')
    assert train.sum() == 480 and val.sum() == 120
    data['censored'][4] = True
    with pytest.raises(ValueError,match='censored'):
        study.check_development(data,'pilot')
    data['censored'][4] = False
    with pytest.raises(ValueError,match='size'):
        study.check_development(data,'development')


def test_native_development_truth_requires_exact_authenticated_values():
    original = np.array([121., np.nextafter(np.float32(121.), np.float32(np.inf)), 60.], dtype=np.float32)
    data = {'row_index': np.array([1, 0]), 'truth': original[[1, 0]].astype(np.float64)}
    restored = study.restore_native_development_truth(data, original)
    assert restored['truth'].dtype == np.float32
    assert float(np.median(restored['truth'])) == float(np.median(original[:2]))
    assert float(np.median(restored['truth'])) != float(np.median(data['truth']))
    assert data['truth'].dtype == np.float64
    altered = dict(data, truth=data['truth']+1e-8)
    with pytest.raises(ValueError, match='not lossless'):
        study.restore_native_development_truth(altered, original)
    with pytest.raises(ValueError, match='source-matched'):
        study.restore_native_development_truth(dict(data, row_index=np.array([0, 1])), original)
    with pytest.raises(ValueError, match='must be float32'):
        study.restore_native_development_truth(data, original.astype(np.float64))


def test_paired_loss_inference_retains_early_and_censor():
    d = {'truth':np.array([10.,100.,800.]),'defined':np.ones(3,bool),
         'censored':np.array([False,False,True]),'fit_success':np.array([True,False,True]),
         'pred_raw':np.array([20.,70.,100.]), 'pred_piecewise':np.array([30.,70.,90.]),
         'pred_prior':np.array([40.,70.,80.]), 'pred_median_shift':np.array([25.,70.,100.])}
    result = study.summarize({1:d},200.)
    assert result['coverage']['1']['early_known'] == 1
    assert result['coverage']['1']['censored'] == 1
    assert result['coverage']['1']['fit_failures'] == 1
    assert result['paired']['piecewise_minus_prior']['estimate'] == pytest.approx(-5.)
    assert result['methods']['raw']['n'] == 2


def test_seed_identity_and_model_validation():
    with pytest.raises(ValueError,match='seed'):
        study.validate_ids({2:{'case_id':np.arange(2)}},(1,),2)
    with pytest.raises(ValueError,match='case IDs'):
        study.validate_ids({1:{'case_id':np.array([0,0])}},(1,),2)
    cal = Calibrator(np.zeros(9),0.,60.,80.,3,3)
    prior = SelectedPrior(0.,(0.,1.,1.,1.,1.,1.),1)
    doc = study.model_document(cal,prior)
    restored,selected = study.load_model(doc)
    np.testing.assert_array_equal(restored.coefficients,np.zeros(9))
    assert selected.sigma == 0
    doc['prior']['sigma'] = .2
    with pytest.raises(ValueError,match='prior'):
        study.load_model(doc)


def test_verify_recomputes_summary_and_detects_mutation(tmp_path,monkeypatch):
    split = np.array(['train','train','validation'])
    first = np.float32(121.)
    second = np.nextafter(first, np.float32(np.inf))
    truth = np.array([first, second, 110.], dtype=np.float32)
    data = {'split':split,'truth':truth,'censored':np.zeros(3,bool),
            'defined':np.ones(3,bool),'fit_success':np.ones(3,bool), 'J':np.full(3,.8),
            'k':np.full(3,.5),'state_energy':np.tile(np.ones(4,dtype=complex)/2,(3,1)),
            'fit_raw':np.full(3,50.), 'early':np.zeros(3,bool), 'undefined':np.zeros(3,bool)}
    cal = Calibrator(np.zeros(9),0.,float(np.median(truth[:2])),float(second),2,2)
    prior = SelectedPrior(0.,(0.,1.,1.,1.,1.,1.),1)
    study.add_predictions(data,cal,prior)
    summary = study.training_summary(data,cal.train_max)
    out = tmp_path/'artifact'
    out.mkdir()
    study.write_artifact(out,study.model_document(cal,prior),{'development.npz':data},summary,
                         {'schema':'dimer_calibration_study_v1','kind':'training','phase':'pilot'})
    monkeypatch.setattr(study,'verify_training_source',lambda *args: None)
    monkeypatch.setattr(study,'verify_fitted_thresholds',lambda *args: None)
    monkeypatch.setattr(study,'check_development',lambda d,p: (d['split']=='train',d['split']=='validation'))
    assert study.verify_artifact(out)['status'] == 'verified'
    document = json.loads((out/'summary.json').read_text())
    document['train']['methods']['raw']['mae'] += 1
    (out/'summary.json').write_text(json.dumps(document))
    with pytest.raises(ValueError,match='hash mismatch'):
        study.verify_artifact(out)


def test_predictors_ignore_truth_changes():
    cal = Calibrator(np.zeros(9),0.,60.,80.,3,3)
    prior = SelectedPrior(0.,(0.,1.,1.,1.,1.,1.),1)
    data = {'truth':np.array([40.]), 'J':np.array([.8]), 'k':np.array([.5]),
            'state_energy':np.ones((1,4),complex)/2, 'fit_raw':np.array([50.]),
            'fit_success':np.array([True])}
    study.add_predictions(data,cal,prior)
    before = {name:data[f'pred_{name}'].copy() for name in study.METHODS}
    data['truth'][0] = 100000.
    study.add_predictions(data,cal,prior)
    for name in study.METHODS:
        np.testing.assert_array_equal(before[name],data[f'pred_{name}'])


def test_training_uses_only_train_for_fit_and_validation_for_sigma(tmp_path, monkeypatch):
    import scripts.dimer_calibration_inputs as inputs
    n = 600
    data = {'split':np.array(['train']*480+['validation']*120),
            'truth':np.r_[np.full(480,60.),np.full(120,90.)], 'censored':np.zeros(n,bool),
            'row_index':np.arange(n),
            'J':np.full(n,.8), 'k':np.full(n,.5), 'state_energy':np.ones((n,4),complex)/2,
            'fit_raw':np.full(n,50.), 'fit_success':np.ones(n,bool)}
    source_path = tmp_path/'source.npz'
    source_path.write_bytes(b'authenticated fixture')
    input_manifest = {'phase':'pilot','train_median':60.,'train_cap':60.,
        'raw_archive_sha256':'raw','source_archive_sha256':study.digest(source_path),
        'historical_archive_sha256':'historic','evidence_manifest_sha256':'evidence'}
    input_dir = tmp_path/'input'
    input_dir.mkdir()
    (input_dir/'manifest.json').write_text('{}')
    monkeypatch.setattr(inputs,'load_artifact',lambda _: (input_manifest,data))
    monkeypatch.setattr(inputs,'load_source',lambda: {'archive_path': source_path,
                        'data': {'t_decoh_abs': data['truth'].astype(np.float32)}})
    calls = []
    def train(features,truth):
        assert truth.dtype == np.float32
        calls.append(('train',len(truth),float(truth.mean())))
        return Calibrator(np.zeros(9),0.,60.,60.,480,480)
    def choose(cal,features,truth):
        assert truth.dtype == np.float32
        calls.append(('validation',len(truth),float(truth.mean())))
        return SelectedPrior(0.,(0.,1.,1.,1.,1.,1.),120)
    monkeypatch.setattr(study,'train_calibrator',train)
    monkeypatch.setattr(study,'select_prior_sigma',choose)
    study.develop(input_dir,tmp_path/'training')
    assert calls == [('train',480,60.),('validation',120,90.)]
    result = json.loads((tmp_path/'training'/'summary.json').read_text())
    assert result['train']['coverage']['0']['n'] == 480
    assert result['validation']['coverage']['0']['n'] == 120
    with pytest.raises(FileExistsError):
        study.develop(input_dir,tmp_path/'training')


def test_bath_variants_require_pinned_preflight_and_same_function(monkeypatch):
    import hashlib
    import inspect
    import scripts.dimer_calibration_inputs as inputs
    from src.physics.kondo_bath import bath_rate
    actual = study.digest(study.ROOT/'src/physics/kondo_bath.py')
    other = 'a'*64
    manifest = {'kondo_bath_file_sha256':other,
                'bath_rate_source_sha256':hashlib.sha256(inspect.getsource(bath_rate).encode()).hexdigest()}
    source = {'verification':{'manifest_matches_pinned_commit':True},
              'allowed_kondo_hashes':{actual,other}}
    monkeypatch.setattr(inputs,'load_source',lambda: source)
    study.verify_bath_provenance(manifest)
    source['verification']['manifest_matches_pinned_commit'] = False
    with pytest.raises(ValueError,match='authenticated'):
        study.verify_bath_provenance(manifest)
    manifest['bath_rate_source_sha256'] = 'bad'
    with pytest.raises(ValueError,match='bath_rate'):
        study.verify_bath_provenance(manifest)
