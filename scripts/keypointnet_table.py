"""Aggregate KeypointNet runs into the paper table (per-category mean over subsets,
then Mean / Median over categories).

  python scripts/keypointnet_table.py --runs_dir runs/keypointnet [--out table.md]

Expects <runs_dir>/<run_name>/results.json as written by eval_keypointnet.py.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

T = ('0.05', '0.10', '0.15', '0.20')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs_dir', required=True)
    p.add_argument('--out', default=None, help='optional markdown output')
    a = p.parse_args()
    by_cat = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.runs_dir, '*', 'results.json'))):
        r = json.load(open(f))
        if r.get('pairs_missing'):
            print(f'WARNING: {f} is incomplete ({r["pairs_missing"]} pairs missing)')
        by_cat[r['category']].append(r)
    if not by_cat:
        raise SystemExit(f'no results.json under {a.runs_dir}')
    rows = []
    for cat in sorted(by_cat):
        rs = by_cat[cat]
        rows.append((cat.capitalize(), len(rs), *[np.mean([r['pck'][t] for r in rs]) for t in T],
                     np.mean([r['gt_used_rate'] for r in rs]),
                     np.mean([r['pairs_retained'] / r['pairs_total'] for r in rs])))
    vals = np.array([r[2:] for r in rows], dtype=float)
    lines = ['| Category | subsets | PCK@.05 | PCK@.10 | PCK@.15 | PCK@.20 | GT-used | pairs kept |',
             '|---|---|---|---|---|---|---|---|']
    fmt = lambda name, n, v: f'| {name} | {n} | ' + ' | '.join(f'{x:.2f}' for x in v[:4]) + \
        f' | {v[4]:.3f} | {v[5]:.3f} |'
    lines += [fmt(r[0], r[1], r[2:]) for r in rows]
    lines += [fmt('**Mean**', '', vals.mean(0)), fmt('**Median**', '', np.median(vals, 0))]
    text = '\n'.join(lines)
    print(text)
    if a.out:
        open(a.out, 'w').write(text + '\n')


if __name__ == '__main__':
    main()
