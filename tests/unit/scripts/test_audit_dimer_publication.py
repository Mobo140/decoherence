import json
import sys

import pytest

from scripts import audit_dimer_publication as audit


def test_rounding_and_sign_are_checked():
    assert audit.rounded_match('1.663',1.662532)['ok']
    assert not audit.rounded_match('1.662',1.662532)['ok']
    assert audit.rounded_match('-0.141',-.141181)['ok']
    assert not audit.rounded_match('+0.141',-.141181)['ok']
    assert audit.rounded_match('63\\,000',63000)['ok']
    assert audit.rounded_match('-0{,}141',-.141181,russian=True)['ok']
    assert audit.rounded_match('2,621',2.621266,russian=True)['ok']


def test_english_checks_named_paragraph_and_order(tmp_path,monkeypatch):
    monkeypatch.setattr(audit,'PAPER',tmp_path)
    path = tmp_path/'paper.tex'
    path.write_text('Our selected comparison is 1.20 and -0.50.\n\nElsewhere 9.99 and +0.50.\n')
    block = {'name':'test','file':'paper.tex','anchor':'Our selected comparison',
             'kind':'paragraph','keys':['a','b']}
    facts = {'a':{'value':1.204,'source':'archive:a'},'b':{'value':-.496,'source':'archive:b'}}
    assert audit.audit_block(block,facts)['status'] == 'passed'
    path.write_text('Our selected comparison is -0.50 and 1.20.\n\nElsewhere 1.20 and -0.50.\n')
    assert audit.audit_block(block,facts)['status'] == 'failed'
    path.write_text('Our selected comparison is 1.20 and +0.50.\n\nElsewhere -0.50.\n')
    assert audit.audit_block(block,facts)['status'] == 'failed'


def test_russian_section_captures_tex_decimal_and_interval(tmp_path,monkeypatch):
    monkeypatch.setattr(audit,'ROOT',tmp_path)
    (tmp_path/'ru.tex').write_text('НАЧАЛО разница $-0{,}141$ $[-0{,}234;\\, -0{,}051]$ КОНЕЦ')
    specs = [{'name':'paired','path':'ru.tex','start':'НАЧАЛО','end':'КОНЕЦ',
              'pattern':r'разница\s+\$(?P<delta><N>)\$\s+\$\[(?P<low><N>);\\,\s*(?P<high><N>)\]\$',
              'fields':{'delta':'d','low':'l','high':'h'}}]
    facts = {'d':{'value':-.141181,'source':'archive:delta'},
             'l':{'value':-.234373,'source':'archive:lower'},
             'h':{'value':-.051392,'source':'archive:upper'}}
    assert audit.audit_russian(specs,facts)[0]['status'] == 'passed'
    (tmp_path/'ru.tex').write_text('НАЧАЛО разница $+0{,}141$ $[-0{,}234;\\, -0{,}051]$ КОНЕЦ')
    assert audit.audit_russian(specs,facts)[0]['status'] == 'failed'


def test_output_is_exclusive_before_any_audit(tmp_path,monkeypatch):
    output = tmp_path/'existing.json'
    output.write_text('do not alter')
    monkeypatch.setattr(sys,'argv',['audit','--output',str(output)])
    monkeypatch.setattr(audit,'audit',lambda *_: pytest.fail('must not inspect or write'))
    with pytest.raises(FileExistsError):
        audit.main()
    assert output.read_text() == 'do not alter'


def test_floor_unique_case_and_algebraic_consistency():
    row = {'B':63000, 'kappa':.01, 'T_minus':147.23841186065803,
           'T_plus':160.5500335055753, 'root_separation':13.311621644917267,
           'TV_upper_via_affinity':.24615612570512352, 'mae_lower_sharper':5.017442216975985}
    document = {'settings':[{'J':.8,'k':.5,'lower_checks':{'cases':[row]}}]}
    setting, selected = audit.floor_example(document)
    assert setting['J'] == .8 and selected is row
    broken = dict(row, mae_lower_sharper=row['mae_lower_sharper']+.01)
    with pytest.raises(ValueError, match='inconsistent'):
        audit.floor_example({'settings':[{'J':.8,'k':.5,'lower_checks':{'cases':[broken]}}]})
    with pytest.raises(ValueError, match='exactly one'):
        audit.floor_example({'settings':[{'J':.8,'k':.5,'lower_checks':{'cases':[row,row]}}]})


def test_floor_strict_upper_bound_is_not_rounded_and_checks_wording(tmp_path, monkeypatch):
    tv = .24615612570512352
    assert audit.strict_upper_match('0.247', tv)['ok']
    assert not audit.strict_upper_match('0.246', tv)['ok']
    assert not audit.strict_upper_match(str(tv), tv)['ok']
    assert audit.strict_upper_match('0{,}247', tv, russian=True)['ok']
    assert not audit.strict_upper_match('0{,}246', tv, russian=True)['ok']
    monkeypatch.setattr(audit, 'PAPER', tmp_path)
    file = tmp_path/'floor.tex'
    block = {'name':'floor', 'file':'floor.tex', 'anchor':'Example', 'kind':'paragraph',
             'keys':[None], 'strict_upper_bounds':[(0, 'tv', r'variation\s+is\s+below\s+(?P<bound><N>)')]}
    facts = {'tv':{'value':tv, 'source':'fixture'}}
    file.write_text('Example variation is below 0.247.\n')
    assert audit.audit_block(block, facts)['status'] == 'passed'
    file.write_text('Example variation is below 0.246.\n')
    assert audit.audit_block(block, facts)['status'] == 'failed'
    file.write_text('Example variation is above 0.247.\n')
    assert audit.audit_block(block, facts)['status'] == 'failed'


def test_floor_russian_upper_bound_negative(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    file = tmp_path/'floor.tex'
    spec = {'name':'floor', 'path':'floor.tex', 'start':'START', 'end':'END',
            'pattern':r'меньше\s*\$(?P<tv><N>)\$', 'fields':{},
            'strict_upper_bounds':{'tv':'floor.tv'}}
    facts = {'floor.tv': {'value':.24615612570512352, 'source':'fixture'}}
    file.write_text('START меньше $0{,}247$ END')
    assert audit.audit_russian([spec], facts)[0]['status'] == 'passed'
    file.write_text('START меньше $0{,}246$ END')
    assert audit.audit_russian([spec], facts)[0]['status'] == 'failed'
