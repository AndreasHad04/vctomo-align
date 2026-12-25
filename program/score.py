"""score.py: the tables of the README, from the measured points in test/ and the transform files alone. Run getsets.py first, no scan data is needed.

test/points.csv      3,896 points of the old volumes. For those that were kept: the true place in the new volume, measured in three ways, and the direction across the sheet.
test/new_places.csv  4,660 places of two scrolls that were measured after HARMOS had been fitted, where its fit missed most. They were used in the fit afterwards,
                     so HARMOS is judged there by the two files from before, in test/before/.

To score files of your own, add a function from old to new places, points (n, 3) x y z, to what load() in sets.py returns."""
import csv
import json

import numpy as np

from sets import NAMES, SCROLLS, load
from work import REPO, file_of, now

SETS, SHEET = (*NAMES, 'HARMOS'), 'HARMOS --sheet'
LABEL = {'ours': 'ours of December 24'}
WAYS = dict(block='block of 64 voxels, normalised correlation', piece='piece of the sheet, 41 x 41 x 19 voxels (7 scrolls)', phase='block of 64 voxels, phase correlation')


def table(file):
    rows = list(csv.DictReader(open(REPO / 'test' / file)))
    at = lambda part, *names: np.array([[float(r[n] or 'nan') for n in names] for r in part])
    out = {}
    for s in SCROLLS:
        part = [r for r in rows if r['scroll'] == s and r.get('status', 'kept') == 'kept']
        if part:
            out[s] = dict(old=at(part, 'x_old', 'y_old', 'z_old'), normal=at(part, 'nx', 'ny', 'nz'), segment=[r.get('segment', '') for r in part], drawn=sum(r['scroll'] == s for r in rows),
                          **{w: q for w in WAYS if f'x_new_{w}' in rows[0] for q in [at(part, *(f'{a}_new_{w}' for a in 'xyz'))] if np.isfinite(q).any()})
    return out


def places(s, d, file):
    """where every set puts the points of a scroll, and the matrix alone"""
    t, T = now().Transform(file), load(s)
    out = {a: f(d['old']) for a, f in T.items()}
    out['HARMOS'], out[SHEET] = t(d['old']), t(d['old'], False, d['normal'])
    t.fine = t.bend = None
    out['matrix alone'] = t(d['old'])
    return out


def numbers(e):
    e = e[np.isfinite(e)]
    return [float(np.median(e)), float(np.percentile(e, 90)), float((e > 1).mean())]


def compare(points, files):
    """errors by way of measuring, scroll and set: 3D, and across the sheet"""
    E = {}
    for s, d in points.items():
        for a, q in places(s, d, files[s]).items():
            for w in WAYS:
                if w in d:
                    E[w, s, a] = np.linalg.norm(q - d[w], axis=1)
                    E[w + ' across', s, a] = np.abs(((q - d[w]) * d['normal']).sum(1))
    R = {}
    for w, s, a in E:
        R.setdefault(w, {}).setdefault(s, {})[a] = numbers(E[w, s, a])
    for w, a in {(w, a) for w, _, a in E}:
        R[w].setdefault('all', {})[a] = numbers(np.concatenate([e for (v, _, b), e in E.items() if v == w and b == a]))
    return R


def results():
    points, new = table('points.csv'), table('new_places.csv')
    first = compare(points, {s: file_of(REPO / 'transforms', s) for s in points})
    return points, first, new, compare(new, {s: REPO / f'test/before/{s}.json' for s in new})


def line(name, r, sets):
    low = min(sets, key=lambda a: r[a][0])
    return f'| {name} | ' + ' | '.join(('**{}**' if a == low else '{}').format(f'{r[a][0]:.2f} / {r[a][1]:.2f}') for a in sets) + ' |'


def main():
    points, R, new, F = results()
    sets = (*SETS[1:4], 'ours', 'HARMOS', SHEET)
    print('Distance from the true place in voxels, median / 90 percent\n\n| | ' + ' | '.join(LABEL.get(a, a) for a in sets) + ' |\n|' + '---|' * (len(sets) + 1))
    for w, name in WAYS.items():
        print(line(name, R[w]['all'], sets))
        print(line('the same, only across the sheet', R[w + ' across']['all'], sets))
    for w in ('block', 'phase'):
        print(line(f"{sum(len(d['old']) for d in new.values()):,} places measured after the fit, {w}", F[w]['all'], sets))
    print('\nBlock of 64 voxels, every scroll\n\n| scroll, points | ' + ' | '.join(LABEL.get(a, a) for a in sets) + ' |\n|' + '---|' * (len(sets) + 1))
    for s, d in points.items():
        print(line(f"{s}, {len(d['old'])} of {d['drawn']}", R['block'][s], sets))
    print('\nPhase correlation, every scroll\n\n| scroll | ' + ' | '.join(LABEL.get(a, a) for a in sets) + ' |\n|' + '---|' * (len(sets) + 1))
    for s in points:
        print(line(s, R['phase'][s], sets))
    json.dump(dict(points=R, new_places=F), open(REPO / 'test/scores.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
