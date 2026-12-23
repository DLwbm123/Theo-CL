"""Check the two locked panels and reproduce the tables, using only the standard library."""
import csv
from collections import Counter
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
BLOCKS = (1, 68, 135, 203, 270)
RATIOS = (.10, .01)
MODES = 'FPL'
RANK = dict(F=288, P=32, L=2)
KEYS = ('gain', 'old_ce', 'old_kl', 'new_ce', 'old_pp', 'new_pp')
TOL = 1e-8


def read(path):
    with path.open(newline='') as fp:
        for row in csv.DictReader(fp):
            yield {k: v if k in ('mode', 'status', 'reference_status') else float(v)
                   for k, v in row.items()}


def save(path, records):
    with path.open('w', newline='') as fp:
        out = csv.DictWriter(fp, fieldnames=list(records[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def validate(directory, seeds):
    data = {}
    for r in read(directory / 'branches.csv'):
        k = r['seed'], r['task'], r['block'], r['ratio'], r['mode']
        assert k not in data and all(isfinite(v) for v in r.values() if isinstance(v, float)), k
        data[k] = r
        tag = k[-1]
        assert r['reference'] in (0, 1) and r['feasible'] in (0, 1)
        assert 0 <= r['used'] <= r['feasible'] <= r['reference']
        assert r['used'] == (r['status'] == 'ok')
        assert 0 <= r['rank'] <= RANK[tag] and 0 <= r['iterations'] <= 8
        assert isclose(r['d'], r['length'] * r['ratio'])
        assert isclose(r['predicted'], r['d'] * r['slope'])
        assert r['length_error'] <= TOL
        if r['feasible']:
            assert r['attempt_error'] <= TOL and r['orth'] <= TOL
        if r['used']:
            assert r['reference_status'] == 'accept' and r['gain'] == r['gain_attempt'] > 0
            assert abs(r['move'] - r['d']) <= TOL
            assert r[dict(F='center_max', P='case_max', L='batch_max')[tag]] <= TOL
        else:
            assert all(abs(r[f]) < 1.e-12 for f in KEYS + ('move', 'harmed', 'flips'))
        assert 0 <= r['harmed'] <= 32 and 0 <= r['flips'] <= 32
    assert set(data) == set(product(seeds, (2, 3), BLOCKS, RATIOS, MODES))
    for site in product(seeds, (2, 3), BLOCKS):
        points = [data[site + pair] for pair in product(RATIOS, MODES)]
        for k in ('length', 'reference', 'reference_status', 'shared_seconds'):
            assert len({r[k] for r in points}) == 1, (site, k)
        for a, b in zip(points[:3], points[3:]):
            assert a['slope'] == b['slope'] and a['rank'] == b['rank']
        for a, b in zip(points[:2], points[1:3]):
            assert a['slope'] <= b['slope'] + 1e-9
    cost = list(read(directory / 'cost.csv'))
    assert [r['seed'] for r in cost] == list(seeds)
    print(directory.name, len(data), Counter(r['status'] for r in data.values()),
          'seconds', *(round(sum(r[f] for r in cost), 2) for f in ('train_seconds', 'probe_seconds')))
    return data


def describe(rows, mode, ratio):
    ok = [r for r in rows if r['used']]
    def average(k):
        return mean(r[k] for r in rows)
    def largest(k):
        return max(r[k] for r in rows)
    return dict(mode=mode, ratio=ratio, n=len(rows), used=len(ok),
                feasible=int(sum(r['feasible'] for r in rows)),
                full_rank=sum(r['rank'] == RANK[mode] for r in rows),
                **{k: average(k) for k in ('slope', 'predicted') + KEYS},
                gain_over_prediction=average('gain') / average('predicted') if average('predicted') else None,
                harmed=int(sum(r['harmed'] for r in rows)), cases=len(rows)*32,
                flips=int(sum(r['flips'] for r in rows)), mean_q95=average('q95'),
                **{k: largest(k) for k in ('condition', 'center_max', 'case_max', 'batch_max',
                                            'prob_max', 'length_error', 'orth')},
                max_move_error=max((abs(r['move'] - r['d']) for r in ok), default=None),
                mean_iterations=average('iterations'), shared_ms=1000*average('shared_seconds'),
                setup_ms=1000*average('setup_seconds'), solve_ms=1000*average('solve_seconds'))


def contrast(x, y):
    # Every measured difference already uses the unrotated reference as zero.
    row = dict(seed=x['seed'], joint=bool(x['used'] and (y is None or y['used'])))
    row.update({k: x[k] - (y[k] if y else 0.) for k in KEYS})
    return row


def stats(rows):
    return dict(n=len(rows), joint=sum(r['joint'] for r in rows),
                proxy_better=sum(r['gain'] > 0 for r in rows),
                old_better=sum(r['old_ce'] < 0 for r in rows),
                new_better=sum(r['new_ce'] < 0 for r in rows),
                both_better=sum(r['old_ce'] < 0 and r['new_ce'] < 0 for r in rows),
                **{k: mean(r[k] for r in rows) for k in KEYS})


def extent(data, seeds):
    # Exploratory only. A sign match across both radii is not a derivative test.
    rows = []
    for mode in MODES:
        both = [(data[k + (.10, mode)], data[k + (.01, mode)])
                for k in product(seeds, (2, 3), BLOCKS)]
        ok = [(x, y) for x, y in both if x['used'] and y['used']]
        rows.append(dict(mode=mode, joint=len(ok),
                         improved_both=sum(x['old_ce'] < 0 and y['old_ce'] < 0 for x, y in ok),
                         worsened_both=sum(x['old_ce'] > 0 and y['old_ce'] > 0 for x, y in ok),
                         changed_sign=sum(x['old_ce'] * y['old_ce'] < 0 for x, y in ok),
                         old_ce_tied=sum(x['old_ce'] * y['old_ce'] == 0 for x, y in ok)))
    return rows


def aggregate(directory, seeds):
    data = validate(directory, seeds)
    summary, pairs, by_seed = [], [], []
    for ratio in RATIOS:
        sites = list(product(seeds, (2, 3), BLOCKS, (ratio,)))
        for mode in MODES:
            summary.append(describe([data[q+(mode,)] for q in sites], mode, ratio))
        for left, right in ('PF', 'LP', 'FR', 'PR', 'LR'):
            meta = dict(pair=f'{left}-{right}', ratio=ratio)
            diffs = [contrast(data[q+(left,)], None if right == 'R' else data[q+(right,)])
                     for q in sites]
            group = [dict(**meta, seed=s, **stats([r for r in diffs if r['seed'] == s]))
                     for s in seeds]
            by_seed.extend(group)
            cell = stats(diffs)
            for k in KEYS:
                cell[k] = mean(r[k] for r in group)
            wins = sum(r['old_ce'] < 0 for r in group)
            passes = (cell['joint']*5 >= 4*len(sites) and wins*3 >= 2*len(seeds)
                      and cell['old_ce'] <= -1e-6 and cell['new_ce'] <= 1e-5)
            common = [r for r in diffs if r['joint']]
            # Use the planned seed weights even when a seed loses several sites.
            # Keep the site-weighted sensitivity analysis in separate columns.
            by_id = [[r for r in common if r['seed'] == s] for s in seeds]
            matched = [stats(rs) for rs in by_id if rs]
            pairs.append(dict(**meta, **cell, seeds=len(seeds), seeds_better=wins,
                              median_seed_old_ce=median(r['old_ce'] for r in group),
                              common_seeds=len(matched),
                              common_seeds_better=sum(r['old_ce'] < 0 for r in matched),
                              **{'common_'+k: mean(r[k] for r in matched) if matched else None
                                 for k in KEYS},
                              **{'pooled_'+k: mean(r[k] for r in common) if common else None
                                 for k in KEYS},
                              passed=int(passes) if ratio == .10 else ''))
            if ratio == .10:
                print(meta['pair'], cell['joint'], wins, cell['old_better'],
                      *(round(cell[k]*1e6, 3) for k in KEYS[:4]), passes)
    for name, rows in [('summary', summary), ('pairs', pairs), ('seeds', by_seed),
                       ('radii', extent(data, seeds))]:
        save(directory / (name+'.csv'), rows)


if __name__ == '__main__':
    aggregate(ROOT, (8, 9, 10))
    aggregate(ROOT / 'confirm', range(11, 17))
