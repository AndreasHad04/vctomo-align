"""measure.py test|fit|add1 [SCROLL ...]: where the papyrus of every place lies in the new volume, writes out/MODE_SCROLL.npz.
test: blocks of 64 voxels, searched 8 voxels round where each of the four sets puts them, and round a fifth place, ours moved by exactly one voxel along x, y or z in turn.
fit: blocks of 40 voxels, searched 4 voxels round our files of December 24. add1: the same round the first version of the new fit, whose folder is named in the variable START."""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import match
from pack import Pack, there
from fitplaces import FHALF, FREACH
from places import HALF, REACH
from sets import SCROLLS, load
from work import WORK as H, file_of, now

MODE = sys.argv[1]
G = {}


def start(s, mode):
    if mode != 'test':
        match.EDGE = 5
    G.update(old=Pack(H / f'pack/{mode}_old_{s}', 24), new=Pack(H / f'pack/{mode}_new_{s}', 48), T=load(s), z=dict(np.load(H / ('places/' + ('' if mode == 'test' else mode + '_') + s + '.npz'))), mode=mode)
    G['a'] = np.diag(G['T']['ours'].go)[:3][::-1]
    G['reach'], G['first'] = FREACH, G['T']['ours']
    if mode.startswith('add'):                                               # further places: searched round the first version of the new fit
        import more
        G['reach'], G['first'] = more.REACH, now().Transform(file_of(os.environ['START'], s))
    n = HALF if mode == 'test' else FHALF
    G['halves'] = match.board(2 * n, n // 2)


def one(i):
    z, T, a, test = G['z'], G['T'], G['a'], G['mode'] == 'test'
    half, reach = (HALF, REACH) if test else (FHALF, G['reach'])
    if test:
        p = z['p'][i]
        lo = np.rint(p[::-1] - half + .5).astype(int)
        q = np.array([t(p[None])[0] for t in T.values()])
        q = np.r_[q, q[:1] + np.eye(3)[i % 3]]
    else:
        lo = z['fit_lo'][i]
        p = (lo + half - .5)[::-1]
        q = G['first'](p[None])
    out = dict(i=i, p=p, start=q, status='ok')
    try:
        B = G['old'].box(lo, 2 * half)
        Rlo, size = match.region(q[:, ::-1], a, half, reach)
        C, empty = match.smooth(G['new'].box(Rlo, size))
    except ValueError as e:
        return dict(out, status=str(e))
    except KeyError:
        return dict(out, status='not fetched')
    if (B > 0).mean() < 0.6:
        return dict(out, status='outside')
    if empty.mean() > 0.4:
        return dict(out, status='outside')
    r = match.measure(B, C, empty, Rlo, p, lo, q, a, reach, G['halves'])
    if r is None:
        return dict(out, status='flat')
    n, w = match.normal(B)
    nan = np.full(3, np.nan)
    out.update(found=np.array([k['found'] if k else nan for k in r]), corr=np.array([k['corr'] if k else np.nan for k in r]), top=np.array([k['top'] if k else np.nan for k in r]), second=np.array([k['second'] if k else np.nan for k in r]),
               coarse=np.array([k['coarse'] if k else nan for k in r]), halves=np.array(r[0]['halves'] if r[0] else [nan, nan]), sheet=n, flatness=w, std=float(B.std()))
    return out


def main():
    again = 'again' in sys.argv
    for s in [x for x in sys.argv[2:] if x != 'again'] or SCROLLS:
        f = H / f'out/{MODE}_{s}.npz'
        if f.exists() and not again:
            continue
        t0, z = time.time(), np.load(H / ('places/' + ('' if MODE == 'test' else MODE + '_') + s + '.npz'))
        x = z['p'] if MODE == 'test' else z['fit_lo']
        order = np.lexsort((x // 64).T).tolist()
        k, L = (5 if MODE == 'test' else 1), []
        there(H / f'pack/{MODE}_old_{s}', H / f'pack/{MODE}_new_{s}')
        with Pool(int(os.environ.get('WORKERS', 6)), start, (s, MODE)) as pool:
            for r in pool.imap_unordered(one, order, 8):
                L.append(r)
        L.sort(key=lambda r: r['i'])
        blank = dict(found=np.full((k, 3), np.nan), corr=np.full(k, np.nan), top=np.full(k, np.nan), second=np.full(k, np.nan), coarse=np.full((k, 3), np.nan), halves=np.full((2, 3), np.nan), sheet=np.full(3, np.nan), flatness=np.nan, std=np.nan)
        L = [{**blank, **r} for r in L]
        np.savez(str(f) + '.part.npz', **{c: np.array([r[c] for r in L]) for c in L[0]})
        os.replace(str(f) + '.part.npz', f)
        st = np.array([r['status'] for r in L])
        c = np.array([r['corr'][0] for r in L])
        h = np.array([np.linalg.norm(r['halves'][0] - r['halves'][1]) / 2 for r in L])
        e = np.array([np.linalg.norm(r['start'][0] - r['found'][0]) for r in L])
        print(time.strftime('%T'), s, len(L), 'places', {a: int((st == a).sum()) for a in np.unique(st)}, 'found', int(np.isfinite(c).sum()), 'median correlation', round(float(np.nanmedian(c)), 3), 'halves', round(float(np.nanmedian(h)), 3), 'ours off', round(float(np.nanmedian(e)), 3), f'{time.time() - t0:.0f} s', flush=True)
    print(MODE.upper() + '_DONE')


if __name__ == '__main__':
    main()
