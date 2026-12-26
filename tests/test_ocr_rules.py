"""quick checks for the number, GSTIN and sum rules: python tests/test_ocr_rules.py"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from modules.ocr import checks, numbers

BAD = []


def ok(n, a, b):
    print('ok ' if a == b else 'BAD', n, a if a == b else (a, 'expected', b))
    if a != b:
        BAD.append(n)


ok('valid', numbers.gstin('27AAPFU0939F1ZV'), ('27AAPFU0939F1ZV', True))
ok('look-alikes', numbers.gstin('Z7AAPFUO939F1ZV'), ('27AAPFU0939F1ZV', True))
ok('prefix', numbers.gstin('GSTIN:27AAPFU0939FIZV'), ('27AAPFU0939F1ZV', True))
ok('other id', numbers.gstin('958-74-3511'), ('958-74-3511', None))
ok('iban', numbers.gstin('GB77WRBQ31965128414006')[1], None)
ok('correct 1 stays 1', numbers.gstin('29AAKCM4821Q1Z9')[0], '29AAKCM4821Q1Z9')
ok('bad check digit', numbers.gstin('27AAPFU0939F1ZX'), ('27AAPFU0939F1ZX', False))
V = {'total': 28000.0, 'subtotal': 23000.0, (0, 'amount'): 23000.0}
ok(
    'digit fixed by the sum',
    checks.repair(V, {'total': [(23000.0, 0.3), (26000.0, 0.1)]}, 1),
    [('total', 28000.0, 23000.0)],
)
V = {'total': 118.0, 'subtotal': 100.0, 'tax': 18.0, (0, 'amount'): 100.0}
ok(
    'correct page untouched',
    checks.repair(V, {'total': [(113.0, 0.9)], 'tax': [(13.0, 0.9)]}, 1),
    [],
)
V = {'total': 150.0, 'subtotal': 100.0, 'tax': 18.0}
ok('no explanation: untouched', checks.repair(V, {'total': [(160.0, 0.5)]}, 0), [])
V = {'total': 118.0, 'subtotal': 100.0, 'tax': 13.0}
ok(
    'two equal explanations: untouched',
    checks.repair(V, {'total': [(113.0, 0.5)], 'tax': [(18.0, 0.5)]}, 0),
    [],
)
V = {(0, 'quantity'): 3.0, (0, 'unit_price'): 50.0, (0, 'amount'): 160.0}
ok(
    'qty x price',
    checks.repair(V, {(0, 'amount'): [(150.0, 0.2)]}, 1),
    [((0, 'amount'), 160.0, 150.0)],
)
for a, b in (
    (['98,188', '80'], 98188.8),
    (['88.', '000'], 88000.0),
    (['20)000'], 20000.0),
    (['$', '7,50'], 7.5),
    (['1', '234,56'], 1234.56),
    (['1,23,456.00'], 123456.0),
    (['12.50', '3.00'], 12.5),
    (['1l.50'], 11.5),
    (['2', '500'], 2500.0),
):
    ok(' '.join(a), numbers.number(a), b)
sys.exit(bool(BAD))
