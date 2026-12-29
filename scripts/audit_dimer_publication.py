#!/usr/bin/env python3
"""Audit section-bound publication numbers against frozen dimer evidence.

Optional --ru-map JSON provides additional section-bound Russian regex claims.
No experimental result or manuscript file is modified.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re

import numpy as np

from scripts.verify_dimer_evidence import paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'experiments/results/dimer_readout_20261215'
PAPER = ROOT/'paper/paper_2'
NUMBER_EN = re.compile(r'(?<![A-Za-z0-9.])[-+]?\d+(?:\\,\d{3})*(?:\.\d+)?(?![A-Za-z0-9])')
NUMBER_RU = r'[-+]?\d+(?:(?:\\,|[\u00a0\u202f ])\d{3})*(?:(?:\{,\}|[.,])\d+)?'


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def npz(path: Path) -> dict:
    with np.load(path,allow_pickle=False) as ar:
        return {key:ar[key] for key in ar.files}


def rounded_match(token: str, actual: float, *, russian: bool = False) -> dict:
    """Use the token's displayed precision, preserving a material sign."""
    text = token.strip().replace('−','-').replace('\\,','').replace('\u00a0','').replace('\u202f','').replace(' ','')
    if russian:
        text = text.replace('{,}', '.').replace(',', '.')
    value = float(text)
    decimals = len(text.split('.',1)[1]) if '.' in text else 0
    tolerance = .5 * 10**(-decimals) + 1e-12
    good = bool(np.isfinite(actual) and abs(value-actual) <= tolerance
                and not (abs(actual) >= tolerance and value != 0 and np.signbit(value) != np.signbit(actual)))
    return {'printed':token,'value':value,'archive_value':float(actual),'rounding_tolerance':tolerance,'ok':good}


def strict_upper_match(token: str, actual: float, *, russian: bool = False) -> dict:
    """Check a printed strict upper bound without applying rounding tolerance."""
    text = token.strip().replace('−','-').replace('\\,','').replace('\u00a0','').replace('\u202f','').replace(' ','')
    if russian:
        text = text.replace('{,}', '.').replace(',', '.')
    bound = float(text)
    return {'printed': token, 'printed_bound': bound, 'archive_value': float(actual),
            'ok': bool(np.isfinite(actual) and np.isfinite(bound) and actual < bound)}


def floor_example(document: dict) -> tuple[dict, dict]:
    """Select exactly one specified lower-bound example and check its identity."""
    settings = [s for s in document['settings'] if s['J'] == .8 and s['k'] == .5]
    if len(settings) != 1:
        raise ValueError('coherence floor example must have exactly one J=.8, k=.5 setting')
    cases = [row for row in settings[0]['lower_checks']['cases']
             if row['B'] == 63000 and row['kappa'] == .01]
    if len(cases) != 1:
        raise ValueError('coherence floor example must have exactly one B=63000, kappa=.01 case')
    row = cases[0]
    minus, plus, tv, lower = (float(row[key]) for key in
                              ('T_minus', 'T_plus', 'TV_upper_via_affinity', 'mae_lower_sharper'))
    if (not np.isfinite([minus, plus, tv, lower]).all() or minus <= 0 or plus <= minus
            or not 0 <= tv < 1 or lower <= 0
            or not np.isclose(row['root_separation'], plus-minus, rtol=0, atol=1e-10)
            or not np.isclose(lower, (plus-minus)*(1-tv)/2, rtol=0, atol=1e-10)):
        raise ValueError('coherence floor lower bound is inconsistent with times or TV upper bound')
    return settings[0], row


def paragraph(text: str, marker: str) -> str:
    if text.count(marker) != 1:
        raise ValueError(f'paragraph anchor is not unique: {marker}')
    tail = text.split(marker,1)[1]
    return marker + tail.split('\n\n',1)[0]


def line(text: str, marker: str) -> str:
    matches = [row for row in text.splitlines() if row.startswith(marker)]
    if len(matches) != 1:
        raise ValueError(f'table row anchor is not unique: {marker}')
    return matches[0]


def add_fact(facts: dict, key: str, value, source: str) -> str:
    if key in facts:
        raise ValueError(f'duplicate fact: {key}')
    facts[key] = {'value':float(value), 'source':source}
    return key


def add_pair(facts: dict, prefix: str, record: dict, source: str, interval_key: str = 'interval') -> list[str]:
    values = [record['estimate'],*record[interval_key]]
    return [add_fact(facts,f'{prefix}.{part}',value,f'{source}.{field}') for part,value,field in
            zip(('estimate','low','high'),values,('estimate',f'{interval_key}[0]',f'{interval_key}[1]'))]


def field(facts: dict, key: str, obj: dict, path: tuple, source: str) -> str:
    value = obj
    for part in path:
        value = value[part]
    return add_fact(facts,key,value,source+':'+'/'.join(map(str,path)))


def family_sensitivities() -> list[dict]:
    """Recompute the four 98.75% paired intervals from raw archives."""
    A,B,C,D = [],[],[],[]
    for seed in (152611,152612,152613):
        d = npz(EVIDENCE/'calibrated'/f'seed_{seed}.npz')
        for j in range(3):
            for k in range(3):
                mask = np.all(d['strata']==[1,j,k],axis=1)
                y = d['truth'][mask]
                A.append(np.abs(d['prediction_b63000_five_gls'][mask]-y)-np.abs(d['prediction_b63000_nine_gls'][mask]-y))
    c = npz(EVIDENCE/'probe'/'cases.npz')
    pred = npz(EVIDENCE/'probe'/'forecasts.npz')['forecasts']
    config = load(EVIDENCE/'probe'/'config.json')
    bi = config['budgets'].index(63000)
    for seed in config['seeds']:
        for J in (.4,.8,1.2):
            mask = (c['seed']==seed)&(c['J']==J)&(c['ensemble']==0)&~c['censored'][:,1]
            y = c['crossing'][mask,1]
            B.append(np.abs(pred[mask,1,bi,0,0]-y)-np.abs(pred[mask,1,bi,0,1]-y))
    for seed in (152651,152652,152653):
        d = npz(EVIDENCE/'window'/f'seed_{seed}.npz')
        mask = d['continuous_defined'] & ~d['continuous_censored']
        y = d['continuous'][mask]
        C.append(np.abs(d['window_fit'][mask]-y)-np.mean(np.abs(d['large3200'][mask]-y[:,None]),axis=1))
    for seed in (152711,152712,152713):
        d = npz(EVIDENCE/'adaptive'/f'seed_{seed}.npz')
        for j in range(3):
            for k in range(3):
                mask = np.all(d['strata']==[j,k],axis=1)
                y,p = d['truth'][mask],d['prediction_seven_b63000'][mask]
                D.append(np.abs(p[:,0]-y)-np.abs(p[:,1]-y))
    return [paired_bootstrap(groups,np.random.default_rng(152669),draws=30000,weights=weight,tails=(.00625,.99375))
            for groups,weight in [(A,'equal'),(B,'size'),(C,'equal'),(D,'equal')]]


def facts_and_blocks() -> tuple[dict,list[dict]]:
    """Bind every printed token to a specific data field and text paragraph."""
    facts,blocks = {},[]
    def F(key,obj,path,source):
        return field(facts,key,obj,path,source)
    def V(key,value,source):
        return add_fact(facts,key,value,source)
    def P(prefix,obj,path,source,interval='interval'):
        rec = obj
        for key in path:
            rec = rec[key]
        return add_pair(facts,prefix,rec,source+':'+'/'.join(map(str,path)),interval)
    def B(name,file,anchor,keys,kind='paragraph'):
        blocks.append({'name':name,'file':file,'anchor':anchor,'keys':keys,'kind':kind})

    a = load(EVIDENCE/'calibrated'/'summary.json')
    ac = load(EVIDENCE/'calibrated'/'manifest.json')
    h = load(EVIDENCE/'preparation_readout_final'/'summary.json')
    hm = load(EVIDENCE/'preparation_readout_final'/'manifest.json')
    b = load(EVIDENCE/'probe'/'metrics.json')
    bm = load(EVIDENCE/'probe'/'config.json')
    c = load(EVIDENCE/'window'/'summary.json')['targets']['continuous']
    cm = load(EVIDENCE/'window'/'manifest.json')
    d = load(EVIDENCE/'adaptive'/'summary.json')
    dm = load(EVIDENCE/'adaptive'/'manifest.json')
    e = load(EVIDENCE/'assumptions'/'summary.json')
    em = load(EVIDENCE/'assumptions'/'manifest.json')
    f = load(EVIDENCE/'calibration'/'summary.json')
    fm = load(EVIDENCE/'calibration'/'manifest.json')
    ft = load(EVIDENCE/'calibration_training'/'summary.json')
    model = load(EVIDENCE/'calibration_training'/'model.json')
    g = load(EVIDENCE/'preparation_final'/'summary.json')
    gm = load(EVIDENCE/'preparation_final'/'manifest.json')
    floor_setting, floor_case = floor_example(load(ROOT/'notes/research_20261215/coherence_floor.json'))
    floor_source = 'coherence_floor.json:J=.8,k=.5,B=63000,kappa=.01'
    B('Floor lower-bound example','dimer_floor.tex','For example, at $J=',[
       V('floor.J',floor_setting['J'],floor_source), V('floor.k',floor_setting['k'],floor_source),
       V('floor.kappa',floor_case['kappa'],floor_source), V('floor.B',floor_case['B'],floor_source),
       V('floor.T_minus',floor_case['T_minus'],floor_source), V('floor.T_plus',floor_case['T_plus'],floor_source),
       None, V('floor.mae_lower_sharper',floor_case['mae_lower_sharper'],floor_source)])
    blocks[-1]['strict_upper_bounds'] = [(6, V('floor.TV_upper_via_affinity',
                                                floor_case['TV_upper_via_affinity'],floor_source),
                                         r'variation\s+is\s+below\s+(?P<bound><N>)')]
    a63 = a['metrics']['63000']
    a7 = []
    for seed in ac['seeds']:
        data = npz(EVIDENCE/'calibrated'/f'seed_{seed}.npz')
        for j in range(3):
            for k in range(3):
                m = np.all(data['strata']==[1,j,k],axis=1)
                y = data['truth'][m]
                a7.append(np.abs(data['prediction_b63000_seven_gls'][m]-y)-np.abs(data['prediction_b63000_nine_gls'][m]-y))
    a7rec = paired_bootstrap(a7,np.random.default_rng(np.random.SeedSequence(152603,spawn_key=(30,63000,1))))
    B('A outcomes','dimer_precision.tex','With shots divided equally',[
       V('A.budget',ac['budgets'][1],'calibrated/manifest:budgets[1]'),
       *[F('A.'+x,a63,('ensemble','mixed',x,'mae'),'calibrated/summary') for x in ('five_gls','nine_gls')],
       *P('A.primary',a63,('five_gls_minus_nine_gls','mixed'),'calibrated/summary','percentile_95'),
       *[F('A.'+x,a63,('ensemble','mixed',x,'mae'),'calibrated/summary') for x in ('control','six_gls','seven_gls')],
       *add_pair(facts,'A.seven_nine',a7rec,'calibrated/raw/bootstrap'),
       *[F('A.pure.'+x,a63,('ensemble','pure',x,'mae'),'calibrated/summary') for x in ('three_pure','nine_gls')]])
    B('A sample size','dimer_precision.tex','Three cohorts contain',[
       V('A.per_stratum',ac['n_per_stratum_per_seed'],'calibrated/manifest:n_per_stratum_per_seed'),
       V('A.mixed.n',a63['ensemble']['mixed']['five_gls']['n'],'calibrated/summary:mixed.n'),
       V('A.pure.n',a63['ensemble']['pure']['nine_gls']['n'],'calibrated/summary:pure.n'),
       None,None,None,None,
       V('A.mixed_purity_max',max(row['noiseless_abs_error_max'] for group in a['noiseless_recovery'].values() for row in group if row['ensemble']=='mixed' and row['protocol']=='three'),'calibrated/summary:noiseless_recovery mixed three max')])
    BOUNDS = blocks[-1].setdefault('upper_bounds',[])
    BOUNDS.append((3,4,V('A.general_noiseless_max',max(row['noiseless_abs_error_max'] for group in a['noiseless_recovery'].values() for row in group if row['protocol'] in ('five','six','seven','nine')),'calibrated/summary:noiseless general max')))
    BOUNDS.append((5,6,V('A.pure_noiseless_max',max(row['noiseless_abs_error_max'] for group in a['noiseless_recovery'].values() for row in group if row['ensemble']=='pure' and row['protocol']=='three'),'calibrated/summary:noiseless pure three max')))
    # Additional fact IDs support section-scoped Russian claims and tables.
    for ensemble in ('mixed','pure'):
        for method in ('control','three_pure','five_gls','six_gls','seven_gls','nine_gls'):
            key = f'A.table.{ensemble}.{method}'
            F(key,a63,('ensemble',ensemble,method,'mae'),'calibrated/summary')
    V('B.total.n',bm['n_per_J_ensemble_seed']*len(bm['seeds'])*len(bm['J'])*2,'probe/config:cohort design')
    V('B.reference_shots',63000*.4,'probe/config:40 percent of 63000')
    V('B.five_cell_shots',63000*.6/5,'probe/config:60 percent of 63000 divided by five')
    h63=h['budgets']['63000']['levels'];h1=h63['0.1'];h0=h63['0.0']
    B('H preparation','dimer_precision.tex','We next use 2592',[
       V('H.n',h1['methods']['four']['n'],'preparation_readout_final/summary:n'),
       V('H.per_stratum',hm['n_per_stratum'],'preparation_readout_final/manifest:n_per_stratum'),
       *[V(f'H.level.{i}',x,'preparation_readout_final/manifest:levels') for i,x in enumerate(hm['levels'])],
       V('H.budget',hm['budgets'][1],'preparation_readout_final/manifest:budgets[1]'),
       V('H.primary.level',hm['levels'][1],'preparation_readout_final/manifest:levels[1]'),
       *[F('H.'+x,h1,('methods',x,'mae'),'preparation_readout_final/summary') for x in ('three_pure','four')],
       *P('H.primary',h1,('paired','four_minus_three_pure'),'preparation_readout_final/summary'),
       F('H.epsilon_mae',h1,('epsilon','raw_mae'),'preparation_readout_final/summary'),
       F('H.known',h1,('methods','three_known','mae'),'preparation_readout_final/summary'),
       *P('H.pure_cost',h0,('paired','four_minus_three_pure'),'preparation_readout_final/summary')])
    B('H comparisons','dimer_precision.tex','The additional axis pair',[
       V('H.ten_percent',hm['levels'][1]*100,'preparation_readout_final/manifest:levels[1]*100'),
       *[F('H.'+x,h1,('methods',x,'mae'),'preparation_readout_final/summary') for x in ('seven','nine')],
       *P('H.four_seven',h1,('paired','four_minus_seven'),'preparation_readout_final/summary'),
       V('H.fallback.level',hm['levels'][2],'preparation_readout_final/manifest:levels[2]'),
       V('H.fallback.budget',hm['budgets'][0],'preparation_readout_final/manifest:budgets[0]')])
    d63=d['63000']; d6=d['6300']; dc=d63['contrasts']['seven_adaptive_minus_seven_prior']; ad=d63['aggregate']
    B('D allocation','dimer_precision.tex','A fresh sample of 2592',[
       V('D.n',ad['seven_adaptive']['n'],'adaptive/summary:n'),V('D.per_stratum',dm['n_per_stratum'],'adaptive/manifest:n_per_stratum'),
       V('D.budget',dm['primary_budget'],'adaptive/manifest:primary_budget'),
       V('D.reduction',100*(1-ad['seven_adaptive']['mae']/ad['seven_prior']['mae']),'adaptive/summary:MAE ratio'),
       *add_pair(facts,'D.primary',dc,'adaptive/summary:seven_adaptive_minus_seven_prior','percentile_95'),
       *[F('D.bias.'+x,ad,(x,'bias'),'adaptive/summary') for x in ('seven_adaptive','seven_prior')],
       V('D.stress_budget',dm['budgets'][1],'adaptive/manifest:budgets[1]'),
       *P('D.stress',d6,('contrasts','seven_adaptive_minus_seven_prior'),'adaptive/summary','percentile_95')])
    for budget in (6300,63000):
        for cells in (7,9):
            vals = [str(budget),str(cells)]
            display_budget = r'63\,000' if budget == 63000 else '6300'
            prefix = f'{display_budget} & {cells} &'
            keys = [V(f'D.table.{budget}.{cells}.budget',dm['budgets'][dm['budgets'].index(budget)],'adaptive/manifest:budgets'),
                    V(f'D.table.{budget}.{cells}.cells',cells,'adaptive/manifest:designs')]
            keys += [F(f'D.table.{budget}.{cells}.{policy}',d[str(budget)],('aggregate',f'{"seven" if cells==7 else "nine"}_{policy}','mae'),'adaptive/summary') for policy in ('uniform','prior','adaptive')]
            B(f'D table {budget} {cells}','dimer_precision.tex',prefix,keys,'line')
    d_raw = [npz(EVIDENCE/'adaptive'/f'seed_{seed}.npz') for seed in dm['seeds']]
    k_values, seed_values = [], []
    for ki in range(3):
        samples = []
        for row in d_raw:
            mask = row['strata'][:,1] == ki
            pred,y = row['prediction_seven_b63000'][mask],row['truth'][mask]
            samples.append(np.abs(pred[:,0]-y)-np.abs(pred[:,1]-y))
        k_values.append(float(np.mean(np.concatenate(samples))))
    for row in d_raw:
        pred,y = row['prediction_seven_b63000'],row['truth']
        seed_values.append(float(np.mean(np.abs(pred[:,0]-y)-np.abs(pred[:,1]-y))))
    B('D exploratory strata','dimer_precision.tex','An exploratory breakdown',[
        V('D.strata.budget',dm['budgets'][0],'adaptive/manifest:budgets[0]'),
        *[V(f'D.k.{i}.delta',value,'adaptive/raw:paired loss by k') for i,value in enumerate(k_values)],
        *[V(f'D.k.{i}.value',value,'adaptive/manifest:k') for i,value in enumerate(dm['k'])],
        V('D.k1.contribution',100*k_values[2]/sum(k_values),'adaptive/raw:k1 share of signed improvement'),
        *[V(f'D.seed.{i}.delta',value,'adaptive/raw:paired loss by seed') for i,value in enumerate(seed_values)],
        *P('D.seven_nine',d63,('contrasts','seven_adaptive_minus_nine_adaptive'),'adaptive/summary','percentile_95')])
    other_k_groups = []
    for row in d_raw:
        for j in range(3):
            for k in (0,1):
                mask = np.all(row['strata']==[j,k],axis=1)
                pred,y = row['prediction_seven_b63000'][mask],row['truth'][mask]
                other_k_groups.append(np.abs(pred[:,0]-y)-np.abs(pred[:,1]-y))
    dk = paired_bootstrap(other_k_groups,np.random.default_rng(152749))
    add_pair(facts,'D.k_lt_1',dk,'adaptive/raw:exploratory k<1 bootstrap seed 152749')
    for policy in ('seven_adaptive','seven_prior'):
        numerator = sum(np.abs(row['prediction_seven_b63000'][row['strata'][:,1]<2,0]-row['truth'][row['strata'][:,1]<2]).sum()
                        if policy=='seven_adaptive' else
                        np.abs(row['prediction_seven_b63000'][row['strata'][:,1]<2,1]-row['truth'][row['strata'][:,1]<2]).sum()
                        for row in d_raw)
        denominator = sum(np.count_nonzero(row['strata'][:,1]<2) for row in d_raw)
        V(f'D.k_lt_1.{policy}.mae',numerator/denominator,'adaptive/raw:k<1 paired cases')
    P('D.seven_prior_nine',d63,('contrasts','seven_adaptive_minus_nine_prior'),'adaptive/summary','percentile_95')
    b63=b['groups']['mixed/ou/63000/five/all'];b189=b['groups']['mixed/ou/189000/five/all']
    B('B clock','dimer_forecasting.tex','Three cohorts each contain',[
       V('B.pure.per',bm['n_per_J_ensemble_seed'],'probe/config:n_per_J_ensemble_seed'),
       V('B.mixed.per',bm['n_per_J_ensemble_seed'],'probe/config:n_per_J_ensemble_seed'),
       V('B.s',bm['ou']['s'],'probe/config:ou.s'),V('B.tau',bm['ou']['tau'],'probe/config:ou.tau'),
       F('B.n',b63,('n_cases',),'probe/metrics'),V('B.budget',bm['budgets'][bm['budgets'].index(63000)],'probe/config:budgets'),
       *[F('B.63.'+x,b63,('methods',x,'mae'),'probe/metrics') for x in ('free','unit')],
       F('B.63.delta',b63,('paired_delta_mae_free_minus_unit',),'probe/metrics'),
       F('B.63.low',b63,('paired_delta_percentile_95',0),'probe/metrics'),
       F('B.63.high',b63,('paired_delta_percentile_95',1),'probe/metrics'),
       V('B.high_budget',bm['budgets'][bm['budgets'].index(189000)],'probe/config:budgets'),
       *[F('B.189.'+x,b189,('methods',x,'mae'),'probe/metrics') for x in ('free','unit')],
       F('B.189.delta',b189,('paired_delta_mae_free_minus_unit',),'probe/metrics'),
       F('B.189.low',b189,('paired_delta_percentile_95',0),'probe/metrics'),
       F('B.189.high',b189,('paired_delta_percentile_95',1),'probe/metrics')])
    cagg=c['aggregate']['scores']; seeds=cm['seeds']
    B('C forecast','dimer_forecasting.tex','On three new cohorts of 200',[
       V('C.n_per',cm['n_per_seed'],'window/manifest:n_per_seed'),
       *[F(f'C.{seed}.fit',c,('per_seed',str(seed),'scores','window_fit','mae'),'window/summary') for seed in seeds],
       *[F(f'C.{seed}.network',c,('per_seed',str(seed),'scores','large3200_mean_individual_mae'),'window/summary') for seed in seeds],
       F('C.fit',cagg,('window_fit','mae'),'window/summary'),F('C.network',cagg,('large3200_mean_individual_mae',),'window/summary'),
       *P('C.primary',c,('paired_window_fit_minus_large_mean_loss',),'window/summary','percentile_95'),
       *[F('C.'+x,cagg,(x,'mae'),'window/summary') for x in ('large3200_prediction_ensemble',)],
       F('C.control',cagg,('control480_mean_individual_mae',),'window/summary'),
       *[F('C.'+x,cagg,(x,'mae'),'window/summary') for x in ('physics_large','median_large')],
       F('C.n',cagg,('window_fit','n_total'),'window/summary'),
       V('C.J_error',np.mean([load(EVIDENCE/'window'/'summary.json')['diagnostics'][str(seed)]['mean_abs_J_error'] for seed in seeds]),'window/summary:diagnostics.mean_abs_J_error'),
       V('C.k_error',np.mean([load(EVIDENCE/'window'/'summary.json')['diagnostics'][str(seed)]['mean_abs_k_error'] for seed in seeds]),'window/summary:diagnostics.mean_abs_k_error')])
    for arm,marker in [('nominal','Nominal &'),('impure','10\\% admixture &'),('dephasing','Extra dephasing &')]:
        ec=e['aggregate']['arms'][arm];keys=[]
        if arm=='impure': keys.append(V('E.impure.percent',100*float(re.search(r'\+\s*([0-9.]+)\s*I/4',em['prior_family']['state_impure']).group(1)),'assumptions/manifest:prior_family.state_impure'))
        keys += [F(f'E.{arm}.{name}',ec,(name,'mae'),'assumptions/summary') for name in ('window_fit','large3200_mean_individual','large3200_prediction_ensemble','physics_large')]
        keys += P(f'E.{arm}.contrast',e,('within_arm_fit_contrasts',arm,'mean_individual_loss'),'assumptions/summary','percentile_95')
        B('E '+arm,'dimer_forecasting.tex',marker,keys,'line')
    B('E primary','dimer_forecasting.tex','The primary change',[
        *P('E.primary',e,('contrast_change','dephasing','mean_individual_loss'),'assumptions/summary','percentile_95'),
        None,None,None,None,None,None,None,None,None,None])
    gimp=g['aggregate']['impure'];gnom=g['aggregate']['nominal'];gp=[]
    for method in ('fit_parameter_error','prep_parameter_error'):
        values=[x['impure'][method]['k']['mae'] for x in g['per_seed'].values()]
        gp.append(V('G.k.'+method,np.mean(values),'preparation_final/summary:per_seed.impure.'+method+'.k.mae'))
    eps=V('G.epsilon',np.mean([x['impure']['epsilon_error']['mae'] for x in g['per_seed'].values()]),'preparation_final/summary:per_seed.impure.epsilon_error.mae')
    B('G preparation fit','dimer_forecasting.tex','On 600 new matched pairs',[
       V('G.n',gimp['nuisance']['n'],'preparation_final/summary:aggregate.impure.nuisance.n'),
       V('G.impure.percent',100*float(re.search(r'\+\s*([0-9.]+)\s*I/4',em['prior_family']['state_impure']).group(1)),'assumptions/manifest:prior_family.state_impure (shared generator)'),
       *[F('G.impure.'+x,gimp,(x,'mae'),'preparation_final/summary') for x in ('nuisance','pure','network_individual_mean')],
       *P('G.primary',g,('paired','impure/nuisance_minus_network_individual_mean'),'preparation_final/summary'),
       *gp,eps,*[F('G.nominal.'+x,gnom,(x,'mae'),'preparation_final/summary') for x in ('nuisance','pure')],
       *P('G.purity_cost',g,('paired','nominal/nuisance_minus_pure'),'preparation_final/summary')])
    B('F calibration','dimer_forecasting.tex','Validation slightly favoured',[
       F('F.validation.prior',ft,('validation','methods','prior','mae'),'calibration_training/summary'),
       F('F.validation.spline',ft,('validation','methods','piecewise','mae'),'calibration_training/summary'),
       V('F.n_per',fm['n_per_seed'],'calibration/manifest:n_per_seed'),
       *[F('F.'+x,f,('methods',x,'mae'),'calibration/summary') for x in ('raw','median_shift','prior','piecewise')],
       *P('F.primary',f,('paired','piecewise_minus_prior'),'calibration/summary'),
       *P('F.raw_contrast',f,('paired','piecewise_minus_raw'),'calibration/summary'),
       V('F.reduction',100*(1-f['methods']['piecewise']['mae']/f['methods']['raw']['mae']),'calibration/summary:MAE ratio')])
    B('F training constants','dimer_forecasting.tex','For nominal pure states, let',[None,
       F('F.train_n',model,('calibrator','n_train'),'calibration_training/model'),
       *[V(f'F.knot.{i}',x,'calibration_training/model:knots') for i,x in enumerate(model['knots'])],
       None,None,F('F.train_residual_shift',model,('calibrator','median_residual'),'calibration_training/model')])
    calibration_tree = ast.parse((ROOT/'src/evaluation/dimer_calibration.py').read_text())
    quadrature = next(ast.literal_eval(node.value) for node in calibration_tree.body
                      if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='QUADRATURE_N' for t in node.targets))
    B('F sigma selection','dimer_forecasting.tex','A second control uses the prior implied',[
       None,None,V('F.prior_lower',model['knots'][0],'calibration_training/model:knots[0]'),
       V('F.prior_upper',model['knots'][-1],'calibration_training/model:knots[-1]'),
       V('F.quadrature',quadrature,'src/evaluation/dimer_calibration.py:QUADRATURE_N'),
       F('F.validation.n',model,('prior','n_validation'),'calibration_training/model'),
       F('F.sigma',model,('prior','sigma'),'calibration_training/model'),
       *[V(f'F.sigma_candidate.{i}',x,'calibration_training/model:sigma_candidates') for i,x in enumerate(model['sigma_candidates'])]])
    # Four-family intervals are recalculated from archived row-level paired losses.
    family=family_sensitivities()
    B('Multiplicity sensitivity','dimer_scope.tex','For the first three primary',[
       V('family.draws',30000,'archived predictions:fixed 30000 resamples'),V('family.coverage',98.75,'four-comparison Bonferroni'),
       *[V(f'family.{name}.{side}',rec['interval'][i],f'{name}/raw paired 30000 bootstrap seed 152669')
         for name,rec in zip('ABCD',family) for i,side in enumerate(('low','high'))]])
    K = load(ROOT/'experiments/results/kondo_initial_size_20261213/summary.json')
    development = ROOT/'experiments/results/kondo_initial_size_20261213'
    km = load(development/'development_manifest.json')
    with np.load(development/'development.npz', allow_pickle=False) as archive:
        observation_times = archive['t_obs']
        if not np.all(observation_times == observation_times.flat[0]):
            raise ValueError('Kondo observation time is not constant')
        observation_time = float(observation_times.flat[0])
    labels=[('Transformer, 480','control480'),('Transformer, 3200','large3200'),
            ('Measured slope, 480','physics_control480'),('Measured slope, 3200','physics_large3200'),
            ('Train median, 480','median_control480'),('Train median, 3200','median_large3200')]
    for label,arm in labels:
        keys=[V(f'K.{arm}.train',km['n_control'] if '480' in arm else km['n_train'],'kondo_initial_size/development_manifest')]
        for metric in ('mae','r2','bias','cost3'):
            keys += [F(f'K.{arm}.{metric}.{x}',K,('aggregates',arm,metric,x),'kondo_initial_size/summary') for x in ('mean','physical_sd')]
        B('K table '+arm,'kondo_initial_size_summary.tex',label+' &',keys,'line')
    selection=load(ROOT/'experiments/results/kondo_initial_size_20261213/physical_selection.json')
    B('K interpretation','kondo_initial_size_interpretation.tex','All 600 cases',[
       V('K.total_n',sum(x['n'] for x in K['coverage'] if x['arm']=='large3200'),'kondo/summary:coverage n'),
       V('K.observation_time',observation_time,'kondo/development.npz:t_obs'),
       *[V('K.cap.'+arm,selection[arm]['selected']['cap'],'kondo/physical_selection:selected.cap') for arm in ('control480','large3200')],
       V('K.reduction.control',100*(1-K['aggregates']['large3200']['mae']['mean']/K['aggregates']['control480']['mae']['mean']),'kondo/summary:MAE ratio'),
       V('K.reduction.slope',100*(1-K['aggregates']['large3200']['mae']['mean']/K['aggregates']['physics_large3200']['mae']['mean']),'kondo/summary:MAE ratio'),
       None,*[V('K.over.'+arm,100*K['aggregates'][arm]['overestimate_fraction']['mean'],'kondo/summary:overestimate_fraction') for arm in ('large3200','physics_large3200')]])
    for cohort,seed in enumerate((20261360,20261361,20261362),1):
        for init,model_seed in enumerate((20261350,20261351,20261352),1):
            for label,other in [('Measured slope','physics_large3200'),('Transformer 480','control480')]:
                matches=[x for x in K['contrasts'] if x['physical_seed']==seed and x['model_seed']==model_seed and x['other']==other]
                if len(matches)!=1: raise ValueError('kondo contrast identity mismatch')
                rec=matches[0]; prefix=f'K.pair.{cohort}.{init}.{other}'
                keys=[V(prefix+'.cohort',cohort,'kondo/design:test cohort order'),V(prefix+'.init',init,'kondo/design:model seed order')]
                if other=='control480':keys.append(V(prefix+'.control_n',km['n_control'],'kondo/development_manifest:n_control'))
                keys += [V(prefix+'.delta',rec['delta_mae'],'kondo/summary:contrasts.delta_mae'),
                         V(prefix+'.low',rec['ci95'][0],'kondo/summary:contrasts.ci95[0]'),
                         V(prefix+'.high',rec['ci95'][1],'kondo/summary:contrasts.ci95[1]')]
                B(prefix,'kondo_initial_size_pairs.tex',f'{cohort} & {init} & {label} &',keys,'line')
    # Retrospective two-comparison Kondo intervals, reconstructed from paired losses.
    size_root = ROOT/'experiments/results/kondo_initial_size_20261213'
    pair_values = {'physics_large3200':[], 'control480':[]}
    for seed in (20261360,20261361,20261362):
        data = npz(size_root/f'test_inputs_{seed}.npz')
        preds = [npz(size_root/f'predictions_{seed}_{model_seed}.npz') for model_seed in (20261350,20261351,20261352)]
        y = data['crossing']
        for pred in preds:
            if any(not np.array_equal(pred[key],data[key]) for key in ('trajectory_id','crossing','censored','times')):
                raise ValueError('kondo source prediction identity mismatch')
        large = np.mean(np.abs(np.stack([p['large3200'] for p in preds],axis=1)-y[:,None]),axis=1)
        for comparator in pair_values:
            other = np.mean(np.abs(np.stack([p[comparator] for p in preds],axis=1)-y[:,None]),axis=1)
            pair_values[comparator].append(large-other)
    results = {name:paired_bootstrap(values,np.random.default_rng(152781),draws=30000,tails=(.0125,.9875))
               for name,values in pair_values.items()}
    B('K retrospective intervals','kondo_initial_size_appendix.tex','A retrospective pooled analysis',[
       V('K.bootstrap.draws',30000,'scripts/aggregate_fixed_contrasts.py:DRAWS'),
       V('K.pooled.slope.estimate',results['physics_large3200']['estimate'],'kondo/raw seed 152781 bootstrap'),
       V('K.pooled.control.estimate',results['control480']['estimate'],'kondo/raw seed 152781 bootstrap'),
       V('K.bootstrap.coverage',97.5,'two-comparison Bonferroni'),
       *[V(f'K.pooled.{name}.{side}',results[name]['interval'][i],'kondo/raw seed 152781 bootstrap')
         for name in ('physics_large3200','control480') for i,side in enumerate(('low','high'))]])
    return facts,blocks


def audit_block(block: dict, facts: dict) -> dict:
    path = PAPER/block['file']
    text = path.read_text()
    selected = paragraph(text,block['anchor']) if block['kind']=='paragraph' else line(text,block['anchor'])
    tokens = NUMBER_EN.findall(selected.replace('\\pm','±'))
    expected = block['keys']
    if len(tokens) != len(expected):
        return {'name':block['name'],'file':block['file'],'anchor':block['anchor'],
                'status':'failed','error':f'number count {len(tokens)} != expected {len(expected)}',
                'tokens':tokens}
    checks = []
    for index,key in enumerate(expected):
        if key is None:
            continue
        fact = facts[key]
        result = rounded_match(tokens[index],fact['value'])
        checks.append({'fact':key,'source':fact['source'],'token_index':index,**result})
    for coefficient,exponent,key in block.get('upper_bounds',[]):
        bound = float(tokens[coefficient])*10**int(tokens[exponent])
        checks.append({'fact':key,'source':facts[key]['source'],'printed_bound':bound,
                       'archive_value':facts[key]['value'],'ok':bool(facts[key]['value'] < bound)})
    for index,key,pattern in block.get('strict_upper_bounds',[]):
        fact = facts[key]
        matches = list(re.finditer(pattern.replace('<N>', NUMBER_EN.pattern),selected))
        if len(matches) != 1 or matches[0].group('bound') != tokens[index]:
            checks.append({'fact':key,'source':fact['source'],'token_index':index,
                           'ok':False,'error':'strict upper-bound wording or position mismatch'})
        else:
            checks.append({'fact':key,'source':fact['source'],'token_index':index,
                           **strict_upper_match(tokens[index],fact['value'])})
    return {'name':block['name'],'file':block['file'],'anchor':block['anchor'],
            'status':'passed' if all(x['ok'] for x in checks) else 'failed','checks':checks}


def audit_russian(specs: list[dict], facts: dict) -> list[dict]:
    """Use explicit Russian anchors and named captures mapped to English fact IDs.

    Each entry has path, start, end, pattern and fields mapping capture name to
    fact ID. Replace <N> in the regex with the supported Russian number form.
    Paths are relative to the repository; regex is confined to the named section.
    """
    results = []
    for spec in specs:
        name = spec.get('name',spec['start'])
        try:
            path = (ROOT/spec['path']).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                raise ValueError('Russian file is missing or outside repository')
            text = path.read_text()
            if text.count(spec['start']) != 1:
                raise ValueError('Russian start anchor is not unique')
            tail = text.split(spec['start'],1)[1]
            if spec['end'] not in tail:
                raise ValueError('Russian end anchor missing after start')
            section = tail.split(spec['end'],1)[0]
            pattern = spec['pattern'].replace('<N>',NUMBER_RU)
            matches = list(re.finditer(pattern,section,re.DOTALL))
            if len(matches) != 1:
                raise ValueError(f'Russian claim regex matched {len(matches)} times')
            checks = []
            for group,key in spec['fields'].items():
                fact = facts[key]
                comparison = rounded_match(matches[0].group(group),fact['value'],russian=True)
                checks.append({'fact':key,'source':fact['source'],'capture':group,**comparison})
            for group,key in spec.get('strict_upper_bounds', {}).items():
                fact = facts[key]
                comparison = strict_upper_match(matches[0].group(group),fact['value'],russian=True)
                checks.append({'fact':key,'source':fact['source'],'capture':group,**comparison})
            if not checks:
                raise ValueError('Russian claim has no mapped captures')
            results.append({'name':name,'file':spec['path'],
                            'status':'passed' if all(x['ok'] for x in checks) else 'failed','checks':checks})
        except (ValueError,KeyError,IndexError,re.error) as exc:
            results.append({'name':name,'file':spec.get('path'), 'status':'failed','error':str(exc)})
    return results


def audit(ru_map: Path | None = None) -> dict:
    facts,blocks = facts_and_blocks()
    results = []
    for block in blocks:
        try:
            results.append(audit_block(block,facts))
        except (ValueError,OSError,KeyError) as exc:
            results.append({'name':block['name'],'file':block['file'],'status':'failed','error':str(exc)})
    russian = []
    if ru_map:
        specs = load(ru_map)
        if not isinstance(specs,list) or not specs:
            raise ValueError('Russian claim map must be a nonempty JSON list')
        russian = audit_russian(specs,facts)
    all_results = results+russian
    return {'status':'passed' if all(x['status']=='passed' for x in all_results) else 'failed',
            'scope':'English anchored paragraphs and table rows; optional explicitly mapped Russian sections.',
            'rounding':'Half a unit in the last printed decimal, with sign checked. None tokens are structural, not audited.',
            'limitations':['This checks selected numerical claims, not all prose or the scientific validity of the experiments.',
                           'Source values are read from local summaries or recomputed from local raw archives; no external authenticity is assumed.'],
            'facts':facts,'english':results,'russian':russian}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ru-map',type=Path,help='optional JSON list of explicitly anchored Russian claims')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT/'experiments/results').resolve()):
        parser.error('output must be outside experiment results')
    with args.output.open('x') as out:
        try:
            result = audit(args.ru_map)
        except (ValueError, KeyError, OSError, TypeError) as error:
            result = {'status': 'failed', 'error': str(error)}
        out.write(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    if result['status'] != 'passed':
        parser.exit(1,'publication audit failed; see report\n')


if __name__ == '__main__':
    main()
