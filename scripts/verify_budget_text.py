#!/usr/bin/env python3
"""Check mapped publication numbers against local JSON evidence.

The map names documents, sources and anchored blocks. Checks are pairs of a
printed token and a source path, number, or one of the arithmetic expressions
``percent``, ``percent_change``, ``abs_percent_change``, ``mul`` and ``sub``. Dotted
paths begin with a source alias; list indices are decimal components. No
expressions or file paths are evaluated as code.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(
    r'(?<![A-Za-z0-9._+−-])([+\-−]?\d+(?:\\,\d{3})*'
    r'(?:(?:\{,\}|[.,])\d+)?)(?![A-Za-z0-9_]|\\,\d|\{,\}\d)'
)
DOCUMENT_ROOTS = ('paper', 'notes/research_20261215')
SOURCE_ROOTS = ('experiments/results/dimer_readout_20261215', 'notes/research_20261215')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_file(name, roots, extensions):
    require(isinstance(name, str) and name, 'path must be a nonempty string')
    path = Path(name)
    require(not path.is_absolute() and '..' not in path.parts, 'unsafe path')
    root = ROOT.resolve()
    resolved = (root/path).resolve()
    allowed = [root/prefix for prefix in roots]
    require(resolved.is_relative_to(root) and
            any(base.is_relative_to(root) and resolved.is_relative_to(base) for base in allowed),
            'path is outside allowed directories')
    require(resolved.suffix in extensions and resolved.is_file(), 'missing file or wrong extension')
    return resolved


def token_value(text):
    require(isinstance(text, str), 'printed token must be a string')
    token = text.strip()
    if token.endswith(r'\%'):
        token = token[:-2]
    elif token.endswith('%'):
        token = token[:-1]
    require(NUMBER.fullmatch(token) is not None, f'invalid numeric token: {text}')
    normalized = token.replace('−', '-').replace(r'\,', '').replace('{,}', '.').replace(',', '.')
    try:
        number = Decimal(normalized)
    except InvalidOperation as exc:
        raise ValueError('invalid numeric token') from exc
    decimals = len(normalized.split('.', 1)[1]) if '.' in normalized else 0
    return number, decimals


def document_block(text, anchor, until=None, *, doc="document"):
    require(isinstance(anchor, str) and anchor and text.count(anchor) == 1,
            f'{doc}: anchor {anchor!r} must occur exactly once')
    start = text.index(anchor)
    if until is None:
        match = re.search(r'\n[ \t]*\n', text[start:])
        end = start+match.start() if match else len(text)
    else:
        require(isinstance(until, str) and until and text.count(until, start+len(anchor)) == 1,
                f'{doc}: trailing marker after anchor {anchor!r} must occur exactly once')
        end = text.index(until, start+len(anchor))
    return text[start:end]


def resolve(value, sources):
    if isinstance(value, bool):
        raise ValueError('booleans are not numeric values')
    if isinstance(value, (float, int)):
        number = Decimal(str(value))
    elif isinstance(value, str):
        parts = value.split('.')
        require(len(parts) >= 2 and parts[0] in sources and all(parts), 'invalid source path')
        current = sources[parts[0]]
        for part in parts[1:]:
            if isinstance(current, list):
                require(part.isascii() and part.isdecimal() and int(part) < len(current), 'invalid list index')
                current = current[int(part)]
            else:
                require(isinstance(current, dict) and part in current, 'missing source key')
                current = current[part]
        return resolve(current, sources) if isinstance(current, (int, float)) and not isinstance(current, bool) else _not_number()
    elif isinstance(value, dict):
        require(len(value) == 1, 'expression must contain one operation')
        op, args = next(iter(value.items()))
        if op == 'percent':
            number = 100*resolve(args, sources)
        elif op in ('percent_change', 'abs_percent_change', 'mul', 'sub'):
            require(isinstance(args, list) and len(args) == 2, f'{op} needs two arguments')
            a, b = (resolve(arg, sources) for arg in args)
            if op == 'mul':
                number = a*b
            elif op == 'sub':
                number = a-b
            else:
                require(b != 0, 'percent-change denominator is zero')
                number = 100*(a/b-1)
                if op == 'abs_percent_change':
                    number = abs(number)
        else:
            raise ValueError('unknown expression operation')
    else:
        raise ValueError('unsupported value')
    require(number.is_finite(), 'nonfinite numeric value')
    return number


def _not_number():
    raise ValueError('source value is not a number')


def audit(mapping):
    require(isinstance(mapping, dict) and set(mapping) in ({'documents', 'sources', 'blocks'},
            {'documents', 'sources', 'blocks', 'ordered'}), 'invalid map schema')
    require(isinstance(mapping.get('ordered', False), bool), 'ordered must be a boolean')
    ordered = mapping.get('ordered', False)
    require(isinstance(mapping['documents'], dict) and isinstance(mapping['sources'], dict)
            and isinstance(mapping['blocks'], list), 'invalid map sections')
    docs = {name: safe_file(path, DOCUMENT_ROOTS, ('.tex', '.md')).read_text()
            for name, path in mapping['documents'].items()}
    sources = {name: json.loads(safe_file(path, SOURCE_ROOTS, ('.json',)).read_text())
               for name, path in mapping['sources'].items()}
    results = []
    for block in mapping['blocks']:
        require(isinstance(block, dict) and set(block) in ({'doc', 'anchor', 'checks'},
                {'doc', 'anchor', 'until', 'checks'}), 'invalid block schema')
        require(block['doc'] in docs and isinstance(block['checks'], list) and block['checks'],
                'unknown document or empty checks')
        excerpt = document_block(docs[block['doc']], block['anchor'], block.get('until'), doc=block['doc'])
        present = [token_value(match.group(1)) for match in NUMBER.finditer(excerpt)]
        cursor = 0
        for check in block['checks']:
            require(isinstance(check, list) and len(check) == 2, 'check needs token and value')
            printed, decimals = token_value(check[0])
            actual = resolve(check[1], sources)
            rounded = actual.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
            found = (printed, decimals) in present
            in_order = True
            if ordered:
                match_index = next((i for i in range(cursor, len(present))
                                    if present[i] == (printed, decimals)), None)
                in_order = match_index is not None
                if in_order:
                    cursor = match_index+1
            result = {'doc': block['doc'], 'anchor': block['anchor'], 'token': check[0],
                      'expected': str(actual), 'present': found,
                      'rounded_match': rounded == printed,
                      'ok': found and rounded == printed and in_order}
            if ordered:
                result['in_order'] = in_order
            results.append(result)
    require(results, 'map must contain checks')
    return {'status': 'passed' if all(x['ok'] for x in results) else 'failed', 'checks': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('output must be a new file')
    mapping = json.loads(args.map.read_text())
    report = audit(mapping)
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
