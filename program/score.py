"""score.py [NAME=FOLDER ...]: how far a set of transforms is from the measured places in test/, for our files of December 24 and of December 25 (HARMOS). No scan data is needed, the first run fetches the 39 small files of December 24.

Put yours beside it: python score.py mine=FOLDER. The folder holds a file for each scroll in the format of volume-registration, as SCROLL/PAIR/transform.json or SCROLL_PAIR.json.

test/points.csv      3,896 points of the old volumes. For those that were kept: the true place in the new volume, measured in three ways, and the direction across the sheet.
test/new_places.csv  4,660 places of PHerc0139 and PHerc0358 that were measured after the files of December 25 had been fitted, where the fit missed most. They were used in the fit
                     afterwards, so that version is judged there by the two files from before, in test/before/."""
import csv
import json
import sys

import numpy as np

from sets import SCROLLS, beside, december24
from work import REPO, file_of, now

FIRST, SECOND, SHEET = 'December 24', 'December 25', 'December 25 --sheet'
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


def places(s, d, file, more):
    """where every version puts the points of a scroll"""
    t, out = now().Transform(file), {FIRST: december24(s)(d['old'])}
    out[SECOND], out[SHEET] = t(d['old']), t(d['old'], False, d['normal'])
    for name, folder in more.items():
        f = beside(folder, s)
        out[name] = f(d['old']) if f else np.full(d['old'].shape, np.nan)
    return out


def numbers(e):
    e = e[np.isfinite(e)]
    return [float(np.median(e)), float(np.percentile(e, 90)), float((e > 1).mean())] if len(e) else None


def compare(points, files, more):
    """errors by way of measuring, scroll and version: 3D, and across the sheet"""
    E = {}
    for s, d in points.items():
        for a, q in places(s, d, files[s], more).items():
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


def line(name, r, sets):
    return f'| {name} | ' + ' | '.join(f'{r[a][0]:.2f} / {r[a][1]:.2f} / {r[a][2]:.1%}' if r[a] else 'no file' for a in sets) + ' |'


def main():
    more = dict(a.split('=', 1) for a in sys.argv[1:])
    points, new = table('points.csv'), table('new_places.csv')
    R = compare(points, {s: file_of(REPO / 'transforms', s) for s in points}, more)
    F = compare(new, {s: REPO / f'test/before/{s}.json' for s in new}, more)
    sets = (FIRST, SECOND, SHEET, *more)
    head = lambda first: f'\n| {first} | ' + ' | '.join(sets) + ' |\n|' + '---|' * (len(sets) + 1)
    print('Distance from the measured place in voxels, 3D: median / 90 percent / share over one voxel')
    print(head(f"all {sum(len(d['old']) for d in points.values()):,} points, measured by"))
    for w, name in WAYS.items():
        print(line(name, R[w]['all'], sets))
        print(line('the same, only across the sheet', R[w + ' across']['all'], sets))
    print(head(f"{sum(len(d['old']) for d in new.values()):,} places measured after the fit, by"))
    for w in ('block', 'phase'):
        print(line(WAYS[w].replace('64', '40'), F[w]['all'], sets))
    for w in ('block', 'phase'):
        print('\n' + WAYS[w] + head('scroll, points'))
        for s, d in points.items():
            print(line(f"{s}, {len(d['old'])} of {d['drawn']}", R[w][s], sets))
    json.dump(dict(points=R, new_places=F), open(REPO / 'test/scores.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
