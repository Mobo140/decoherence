import json
import pytest

from scripts import verify_budget_text as audit


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    doc = tmp_path/'paper'/'example.tex'
    doc.parent.mkdir(parents=True)
    doc.write_text('Anchor: 0.794, −19{,}95\\%, 63\\,000, 1,934, 25.0.\n\nNext paragraph.')
    source = tmp_path/'experiments/results/dimer_readout_20261215/final/summary.json'
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({'v': .793585, 'new': 80.05, 'old': 100, 'list': [1.9344], 'fraction': .25}))
    mapping = {'documents': {'en': 'paper/example.tex'},
               'sources': {'I': 'experiments/results/dimer_readout_20261215/final/summary.json'},
               'blocks': [{'doc': 'en', 'anchor': 'Anchor:', 'checks': [
                   ['0.794', 'I.v'], ['-19.95', {'percent_change': ['I.new', 'I.old']}],
                   ['63\\,000', 63000], ['1{,}934', 'I.list.0'],
                   ['25.0', {'percent': 'I.fraction'}]]}]}
    return doc, source, mapping


def test_audit_arithmetic_and_variants(example):
    _, _, mapping = example
    report = audit.audit(mapping)
    assert report['status'] == 'passed'
    assert all(x['ok'] for x in report['checks'])
    assert audit.resolve({'abs_percent_change': ['I.x', 'I.y']}, {'I': {'x': 8, 'y': 10}}) == 20
    assert audit.resolve({'mul': ['I.x', 2]}, {'I': {'x': 8}}) == 16
    assert audit.token_value('−1{,}934\\%') == audit.token_value('-1,934%')


def test_tampering_and_whole_number_boundary(example):
    doc, source, mapping = example
    doc.write_text(doc.read_text().replace('0.794', '10.794'))
    report = audit.audit(mapping)
    assert report['status'] == 'failed' and not report['checks'][0]['present']
    doc.write_text(doc.read_text().replace('10.794', '0.794e3'))
    assert not audit.audit(mapping)['checks'][0]['present']
    doc.write_text(doc.read_text().replace('0.794e3', '0.794'))
    data = json.loads(source.read_text())
    data['v'] = .795
    source.write_text(json.dumps(data))
    assert not audit.audit(mapping)['checks'][0]['rounded_match']


def test_anchor_and_trailing_marker(example):
    doc, _, mapping = example
    mapping['blocks'][0]['until'] = 'Next paragraph.'
    assert audit.audit(mapping)['status'] == 'passed'
    doc.write_text(doc.read_text()+'\nNext paragraph.')
    with pytest.raises(ValueError, match='trailing'):
        audit.audit(mapping)
    doc.write_text('Anchor: 1\n\nAnchor: 2')
    with pytest.raises(ValueError, match='anchor'):
        audit.audit(mapping)


def test_path_and_expression_guards(example, tmp_path):
    _, _, mapping = example
    mapping['documents']['en'] = '../outside.tex'
    with pytest.raises(ValueError, match='unsafe'):
        audit.audit(mapping)
    outside = tmp_path/'outside.tex'
    outside.write_text('Anchor: 1')
    (tmp_path/'paper'/'escape.tex').symlink_to(outside)
    mapping['documents']['en'] = 'paper/escape.tex'
    with pytest.raises(ValueError, match='outside'):
        audit.audit(mapping)
    with pytest.raises(ValueError, match='unknown'):
        audit.resolve({'eval': '1+1'}, {})
    with pytest.raises(ValueError, match='denominator'):
        audit.resolve({'percent_change': [1, 0]}, {})
    with pytest.raises(ValueError, match='list index'):
        audit.resolve('I.a.2', {'I': {'a': [1]}})


def test_no_overwrite_cli(example, tmp_path, monkeypatch):
    import sys

    _, _, mapping = example
    mapping_path = tmp_path/'map.json'
    mapping_path.write_text(json.dumps(mapping))
    output = tmp_path/'result.json'
    monkeypatch.setattr(sys, 'argv', ['audit', '--map', str(mapping_path), '--output', str(output)])
    audit.main()
    assert json.loads(output.read_text())['status'] == 'passed'
    with pytest.raises(SystemExit):
        audit.main()


def test_interval_boundaries_signs_and_number_integrity(example):
    doc, _, mapping = example
    doc.write_text(r'Anchor: $[-0.321,-0.256]$, $[+0.2,0.3]$, $[0{,}1;\,0{,}2]$. '
                   r'False candidates −0.123 and 0.1234.')
    mapping['blocks'][0]['checks'] = [['-0.321', -.321], ['−0.256', -.256],
                                     ['0.2', .2], ['0.3', .3],
                                     ['0{,}1', .1], ['0{,}2', .2]]
    mapping['ordered'] = True
    assert audit.audit(mapping)['status'] == 'passed'
    mapping['blocks'][0]['checks'] = [['0.123', .123]]
    assert not audit.audit(mapping)['checks'][0]['present']


def test_optional_order_checks_allow_intervening_numbers(example):
    doc, _, mapping = example
    doc.write_text('Anchor: 1.0, 9.0, 2.0.\n\nNext')
    mapping['blocks'][0]['checks'] = [['2.0', 2], ['1.0', 1]]
    assert audit.audit(mapping)['status'] == 'passed'
    mapping['ordered'] = True
    report = audit.audit(mapping)
    assert report['status'] == 'failed' and report['checks'][1]['present']
    assert not report['checks'][1]['in_order']
    mapping['blocks'][0]['checks'] = [['1.0', 1], ['2.0', 2]]
    assert audit.audit(mapping)['status'] == 'passed'


def test_anchor_error_identifies_document_and_fragment(example):
    doc, _, mapping = example
    doc.write_text('Nothing to match')
    with pytest.raises(ValueError, match=r"en: anchor 'Anchor:'"):
        audit.audit(mapping)


def test_subtract_before_rounding_and_invalid_arity(example):
    doc, _, mapping = example
    doc.write_text('Anchor: 0.001.\n\nNext')
    mapping['blocks'][0]['checks'] = [['0.001', {'sub': [1.00049, .99951]}]]
    assert audit.audit(mapping)['status'] == 'passed'
    with pytest.raises(ValueError, match='two arguments'):
        audit.resolve({'sub': [1]}, {})
    with pytest.raises(ValueError, match='two arguments'):
        audit.resolve({'sub': [1, 2, 3]}, {})
