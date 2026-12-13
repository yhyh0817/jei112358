"""Check the two numerical witnesses for Fig. 2 against the archived interval."""
import csv
import json
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_row(filename, **fields):
    with (ROOT / 'results' / filename).open(encoding='utf-8-sig', newline='') as stream:
        matches = [r for r in csv.DictReader(stream)
                   if all(r[k] == str(v) for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f'Expected one match in {filename}, found {len(matches)}')
    return matches[0]


def main():
    if not __debug__:
        raise RuntimeError('Run without -O to enable assertions')
    case = json.loads((ROOT / 'reference' / 'setting33.json').read_text(encoding='utf-8'))
    task = case['setting']
    first, second = case['dropped']
    added = case['inserted']
    assert (task, first, second, added) == (33, 41, 63, 66)
    original = find_row('v3_confirm_cases.csv', task=task)
    candidates = find_row('v4_final_candidate_cases.csv', task=task)
    shape = find_row('v3_confirm_spatial_summary.csv', task=task)
    witness = find_row('v4_full_witness_check.csv', task=task, drop=first,
                       drop2=second, add=added)
    n, k, j = int(original['n']), int(candidates['K']), int(candidates['J'])
    assert (n, k, j) == (305, 151, 157)
    assert k == int(original['b']) == case['checks']
    assert j == int(original['joint_lb']) == int(original['joint_ub'])
    assert j - len(case['dropped']) + 1 == case['compatible_release_size'] == 156
    assert comb(j, 2) * (n - j) == int(candidates['all']) == 1_812_408
    assert int(candidates['same']) == int(candidates['realizable']) == 67
    assert int(candidates['endpoint']) == 0 and candidates['status'] == 'interior'
    assert shape['strict_interior'] == '1' and int(shape['strict_slot']) == added
    assert witness['status'] == 'verified'
    proof = [int(index) for index in witness['proof'].split()]
    assert len(proof) == len(set(proof)) == k and all(0 <= v < n for v in proof)
    assert added in proof and not set(case['dropped']).intersection(proof)
    low = Fraction(case['lower_inclusive'], case['scale'])
    high = Fraction(case['upper_inclusive'], case['scale'])
    count_loss = Fraction(witness['value'])
    shape_loss = Fraction(case['geometric_loss'])
    assert case['minimum_loss_approx'] < low <= high < case['maximum_loss_approx']
    assert low <= count_loss <= high and low <= shape_loss <= high
    assert count_loss != shape_loss
    print(f'Setting {task}: K = {k}, original J = {j}, compatible release size = {j-1}.')
    print(f'Interval [{float(low):.12f}, {float(high):.12f}]')
    print(f'Count witness {float(count_loss):.12f}, shape witness {float(shape_loss):.12f}')
    print('PASS. Both losses lie in the recorded interval. Neither endpoint does.')


if __name__ == '__main__':
    main()
