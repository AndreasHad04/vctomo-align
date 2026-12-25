"""table.py [NAME=FOLDER ...]: scores every set of transforms on the same measured points and prints the tables.
A folder given by name holds files for the align.py of this repository, without one it is the folder transforms. It gets two columns: as it is, and with --sheet, for which align.py takes the direction of the sheet
from the segment (here from the segment too, and from the scan where there is none). The variable TRUTH chooses the way of measuring: block, phase or piece.
A point counts if all four starts found it with a correlation over 0.5, the peak stands at least 0.1 above everything 4 voxels or more away, and the four results agree within 0.1 voxel."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from sets import NAMES, SCROLLS, SEGMENTS, load
from work import REPO, WORK as H, file_of, now

CORR, CLEAR, SAME = 0.5, 0.1, 0.1
norm = lambda e: np.linalg.norm(e, axis=-1)


def truth(s):
    """the points of one scroll with their true place in the new volume, and what was dropped and why"""
    z = dict(np.load(H / f'out/test_{s}.npz'))
    f, c, t, u = z['found'][:, :4], z['corr'][:, :4], z['top'][:, :4], z['second'][:, :4]
    n = len(f)
    st = z['status'].astype(str)
    spread = np.max([norm(f[:, i] - f[:, j]) for i in range(4) for j in range(i)], 0)
    why = np.full(n, 'kept', object)
    why[~(spread <= SAME)] = 'starts disagree'
    why[(t - u).min(1) < CLEAR] = 'not unique'
    why[c.min(1) < CORR] = 'correlation'
    why[~np.isfinite(c).all(1)] = 'not found'
    why[st != 'ok'] = 'no papyrus or damaged'
    k = why == 'kept'
    q = f.mean(1)
    if os.environ.get('TRUTH') == 'phase':                                     # the second way of measuring, phase.py
        x = np.load(H / f'out/phase_{s}.npz')
        lost = k & ~(np.isfinite(x['found']).all(1) & (x['height'] > 8))
        why[lost] = 'no clear phase peak'
        k, q = k & ~lost, x['found']
    if os.environ.get('TRUTH') == 'piece':                                     # the piece of the sheet itself, patch.py
        x = np.load(H / f'out/patch_{s}.npz')
        lost = k & ~(np.isfinite(x['found']).all(1) & (x['height'] > 0.5))
        why[lost] = 'piece not found'
        k, q = k & ~lost, x['found']
    z.update(kept=k, why=why, truth=q, block=f.mean(1), noise=(z['halves'][:, 0] - z['halves'][:, 1]) / 2, spread=spread)
    return z


def across(s, z):
    """unit normal of the sheet: from the segment, or for the scrolls without one from the scan itself"""
    if s in SEGMENTS:
        return np.load(H / f'places/{s}.npz')['normal'][z['i']]
    return z['sheet']


def numbers(e, n):
    d, x = norm(e), np.abs((e * n).sum(-1))
    return [np.median(d), np.percentile(d, 90), (d > 1).mean(), np.median(x), np.percentile(x, 90), (x > 1).mean()]


def main():
    new = now()
    extra = {a.split('=')[0]: Path(a.split('=')[1]) for a in sys.argv[1:]} or {'HARMOS': REPO / 'transforms'}
    names, way = [*NAMES, *(a + b for a in extra for b in ('', ' --sheet'))], os.environ.get('TRUTH', 'block')
    E = {}
    for s in SCROLLS if way != 'piece' else SEGMENTS:
        if not (H / f'out/test_{s}.npz').exists() or not all((d / s).exists() for d in extra.values()):
            continue
        z, T = truth(s), load(s)
        k, n = z['kept'], across(s, z)
        p, q = z['p'][k], z['truth'][k]
        for a, d in extra.items():
            t = new.Transform(file_of(d, s))
            T[a], T[a + ' --sheet'] = t, lambda p, back=False, t=t, n=n[k]: t(p, back, n)
        e = {a: T[a](p) - q for a in names}
        c = np.eye(3)[z['i'][k] % 3]
        E[s] = dict(e=e, back={a: T[a](q, True) - p for a in names}, noise=z['noise'][k], n=n[k], why=z['why'], spread=z['spread'][k], corr=z['corr'][k, 0], i=z['i'][k], apart=norm(z['block'][k] - q),
                    moved=norm(z['start'][k, 4] - z['found'][k, 4] - e['ours']), moved_err=norm(z['start'][k, 4] - z['found'][k, 4] - e['ours'] - c), fifth=norm(z['found'][k, 4] - z['truth'][k]))
    whole = dict(e={a: np.concatenate([E[s]['e'][a] for s in E]) for a in names}, n=np.concatenate([E[s]['n'] for s in E]), noise=np.concatenate([E[s]['noise'] for s in E]))
    score = {s: {a: numbers(d['e'][a], d['n']) for a in names} for s, d in [*E.items(), ('all points', whole)]}
    kept = {s: [int((d['why'] == 'kept').sum()), len(d['why'])] for s, d in E.items()}
    why = np.concatenate([d['why'] for d in E.values()]).astype(str)
    out = dict(way=way, names=names, score=score, kept=kept, dropped={str(w): int((why == w).sum()) for w in np.unique(why) if w != 'kept'}, back={a: np.percentile(norm(np.concatenate([d['back'][a] for d in E.values()])), [50, 90]).tolist() for a in names},
               apart={s: float(np.median(d['apart'])) for s, d in E.items()},
               corr=float(np.median(np.concatenate([d['corr'] for d in E.values()]))), spread=float(np.median(np.concatenate([d['spread'] for d in E.values()]))))
    if way == 'block':
        x = {k: np.concatenate([d[k] for d in E.values()]) for k in ('moved', 'moved_err', 'fifth')}
        out['control'] = {k: np.nanpercentile(v, [50, 1, 99]).tolist() for k, v in x.items()}
    x = {s: norm(d['noise']) if way != 'x' else 0 for s, d in [*E.items(), ('all points', whole)]}
    out['noise'] = {s: [float(np.median(v)), float(np.percentile(v, 90)), float(np.median(np.abs((d['noise'] * d['n']).sum(1)))), float(np.percentile(np.abs((d['noise'] * d['n']).sum(1)), 90))] for (s, v), d in zip(x.items(), [*E.values(), whole])}
    json.dump(out, open(H / f"out/score_{way}{'_' + '_'.join(extra) if extra else ''}.json", 'w'))
    show(out)


def show(o):
    """the tables of one way of measuring"""
    f2, names, S = lambda x: f'{x:.2f}', o['names'], o['score']
    for part, title in ((0, 'Distance from the true place (3D)'), (3, 'The part of it across the sheet (normal of the published segment, * from the scan itself)')):
        print(f'### {title}, measured by {o["way"]}: median / 90 percent / share over 1 voxel\n')
        head = ['scroll', 'points', *names, 'noise']
        print('| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head))
        for s, r in S.items():
            k = f"{o['kept'][s][0]} of {o['kept'][s][1]}" if s in o['kept'] else str(sum(v[0] for v in o['kept'].values()))
            star = '*' if part and s in SCROLLS and s not in SEGMENTS else ''
            print('|', s + star, '|', k, '|', ' | '.join(f'{f2(r[a][part])} / {f2(r[a][part + 1])} / {r[a][part + 2]:.0%}' for a in names), '|', ' / '.join(f2(v) for v in o['noise'][s][2 * (part > 0):][:2]), '|')
        print()
    rivals = NAMES[1:]
    print('How many times as much as ours the best other set misses (median, 3D):')
    for a in names[4:]:
        q = {s: min(r[b][0] for b in rivals) / r[a][0] for s, r in S.items()}
        l = [s for s in q if s != 'all points']
        print(f"- {a}: all points {q['all points']:.2f}, scrolls {min(q[s] for s in l):.2f} ({min(l, key=q.get)}) to {max(q[s] for s in l):.2f}, under 1.5 on {[s + ' ' + f2(q[s]) for s in l if q[s] < 1.5]}")
    print('Back from the new volume to the old one, median / 90 percent:', ', '.join(f'{a} {v[0]:.3f} / {v[1]:.3f}' for a, v in o['back'].items()))
    if 'control' in o:
        c = o['control']
        print(f"Controls: ours moved by one voxel is measured {c['moved'][0]:.4f} voxels from ours (1 to 99 percent {c['moved'][1]:.4f} to {c['moved'][2]:.4f}), direction and size of the planted voxel missed by {c['moved_err'][0]:.4f} (99 percent {c['moved_err'][2]:.4f}).")
        print(f"The four starts agree to {o['spread']:.4f}. Correlation at the true place {o['corr']:.3f}. Dropped: {o['dropped']}")


if __name__ == '__main__':
    main()
