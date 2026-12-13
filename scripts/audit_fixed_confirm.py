"""Audit all 96 fixed-certificate Chaksu confirmation packets using the batched sweep kernel.

Usage: python -B scripts/audit_fixed_confirm.py /path/to/seg-audit-v3/packets/confirm/fixed
Requires the compiled sweep library (build via: python -B scripts/demo.py --build --cc cc).
"""
import argparse
import json
import math
import os
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('V2', str(ROOT / 'build'))
sys.path[:0] = [
    str(ROOT / 'original/seg-audit-v2/src'),
    str(ROOT / 'original/seg-audit/tests'),
]

from outside import eye, unpack
from sweep import pairs_for, sides

SCALE = 10**12


def dc(a, b, c):
    return Fraction(2 * c, a + b) if a + b else Fraction(1)


def overlaps(c):
    return c[1] + c[3] + c[5] + c[7], c[2] + c[3] + c[6] + c[7]


def dice_gap(base, y):
    a, b = overlaps(base)
    i, j = overlaps(y)
    t = sum(y)
    return dc(a, t, i) - dc(b, t, j)


def nominal(base):
    return dice_gap(base, [0] * 4 + base[4:])


def stratum_ranges(c, t):
    neither, a, b, both = c
    for i in range(max(0, t - neither - b), min(a + both, t) + 1):
        c0 = max(0, i - a)
        c1 = min(i, both)
        b0 = max(0, t - i - neither)
        b1 = min(b, t - i)
        yield (i, c0 + b0, c1 + b1, t, c0, b1)


def build_stratum(q, j):
    i, _, _, t, c0, b1 = q
    d = max(c0, j - b1)
    return [t - i - j + d, i - d, j - d, d]


def find_integer_counts(c, h, o, sgn, lo_bound, hi_bound):
    nom = nominal(c)
    if h == 0:
        y = [0] * 8
        v = (nom - dice_gap(c, y)) * sgn * SCALE
        return y if lo_bound <= v <= hi_bound else None
    a, b = overlaps(c)
    da, db = a + h, b + h
    lcm_val = math.lcm(da, db, nom.denominator, SCALE)
    low, high = (
        (lo_bound * (lcm_val // SCALE), hi_bound * (lcm_val // SCALE))
        if sgn > 0
        else (-hi_bound * (lcm_val // SCALE), -lo_bound * (lcm_val // SCALE))
    )
    origin = int(nom * lcm_val)
    slope = 2 * (lcm_val // da)
    step = 2 * (lcm_val // db)
    if o >= 0:
        outer = list(stratum_ranges(c[:4], h - o))
        inner = list(stratum_ranges(c[4:], o))
    else:
        outer = list(stratum_ranges([x + y for x, y in zip(c[:4], c[4:])], h))
        inner = [(0, 0, 0, 0, 0, 0)]
    for x in outer:
        for y in inner:
            o2 = origin - slope * (x[0] + y[0])
            lo = max(x[1] + y[1], -((o2 - low) // step))
            hi = min(x[2] + y[2], (high - o2) // step)
            if lo > hi:
                continue
            t = max(x[1], lo - y[2])
            r = build_stratum(x, t)
            if o >= 0:
                z = r + build_stratum(y, lo - t)
            else:
                out0 = [min(u, v) for u, v in zip(r, c[:4])]
                z = out0 + [u - v for u, v in zip(r, out0)]
            assert lo_bound <= sgn * (nom - dice_gap(c, z)) * SCALE <= hi_bound
            return z
    return None


def make_count(v, i, lo_bound, hi_bound):
    p = v['packet']
    c = p['base'][i, 0].tolist()
    h = int(p['area'][i, 0])
    o = int(p['overlap'][i, 0])
    sgn = v['sign']
    a, b = overlaps(c)
    sizes = (
        [h]
        if h >= 0
        else list(dict.fromkeys([sum(c[4:]), a, b, (a + b) // 2, a - c[3] - c[7], b - c[3] - c[7], 0]))
    )
    for t in sizes:
        z = find_integer_counts(c, t, o, sgn, lo_bound, hi_bound)
        if z is not None:
            return z
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixed_dir', type=Path, help='Directory containing fixed confirmation *.npz packets')
    parser.add_argument('--out', type=Path, help='Optional output JSON path')
    args = parser.parse_args()

    packets = sorted(args.fixed_dir.glob('*.npz'), key=lambda p: int(p.stem))
    rows = []
    for pkt in packets:
        eye.cache_clear()
        v = unpack(pkt)
        w_mask = v['visible']
        m, b = int(w_mask.sum()), int(v['b'])
        if m == b:
            rows.append({'task': int(pkt.stem), 'b': b, 'm': m, 'status': 'equal'})
            continue
        ids = np.flatnonzero(~w_mask)
        pairs = pairs_for(w_mask)
        strict_same = strict_ends = outer_same = outer_ends = 0
        witness_ok = False
        if len(ids) and len(pairs):
            a_s, b_s = sides(v, False)
            a_o, b_o = sides(v, True)
            for off in range(0, len(pairs), 384):
                q = pairs[off:off + 384]
                ls, us = a_s.query(q), b_s.query(q)
                lo, uo = a_o.query(q), b_o.query(q)
                oks = ls <= us
                oko = lo <= uo + 1
                ends_s = oks & (
                    ((a_s.l[ids] >= ls) & (b_s.l[ids] <= us))
                    | ((a_s.u[ids] >= ls) & (b_s.u[ids] <= us))
                )
                ends_o = oko & (
                    ((a_o.l[ids] >= lo) & (b_o.l[ids] <= uo + 1))
                    | ((a_o.u[ids] >= lo) & (b_o.u[ids] <= uo + 1))
                )
                strict_same += int(oks.sum())
                strict_ends += int(ends_s.sum())
                outer_same += int(oko.sum())
                outer_ends += int(ends_o.sum())
                if not witness_ok and oks.any() and not ends_o.any():
                    for r_idx, c_idx in np.argwhere(oks):
                        if make_count(v, int(ids[c_idx]), int(ls[r_idx, c_idx]), int(us[r_idx, c_idx])) is not None:
                            witness_ok = True
                            break
        if strict_ends > 0:
            status = 'endpoint'
        elif witness_ok and outer_ends == 0:
            status = 'interior'
        elif outer_same == 0:
            status = 'open'
        else:
            status = 'unresolved'
        rows.append({
            'task': int(pkt.stem),
            'b': b,
            'm': m,
            'status': status,
            'strict_same': strict_same,
            'strict_ends': strict_ends,
            'outer_same': outer_same,
            'outer_ends': outer_ends,
        })

    counts = Counter(r['status'] for r in rows)
    print('Fixed confirmation audit counts:', dict(counts))
    if args.out:
        args.out.write_text(json.dumps({'counts': dict(counts), 'rows': rows}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
