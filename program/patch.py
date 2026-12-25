"""patch.py SCROLL ...: a third way of measuring, on what a segment is used for: the piece of the sheet itself, 41 x 41 voxels along the segment and 19 layers across it, read from the old volume
round the test point and searched in the new one (normalised correlation, least squares). No other sheet takes part. Writes out/patch_SCROLL.npz."""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import ndimage as ni

import match
from pack import Pack, there
from places import HALF
from sets import SEGMENTS, load
from table import across, truth
from work import WORK as H

G = {}
U, L = 20, 9
g = np.stack(np.meshgrid(np.arange(-U, U + 1), np.arange(-U, U + 1), np.arange(-L, L + 1), indexing='ij'), -1).reshape(-1, 3).astype(float)
HAND = (np.arange(len(g)) // 7 + (g[:, 0] // 8 + g[:, 1] // 8)) % 2 == 0


def start(s):
    z = truth(s)
    G.update(old=Pack(H / f'pack/test_old_{s}', 24), new=Pack(H / f'pack/test_new_{s}', 48), z=z, n=across(s, z), a=np.diag(load(s)['ours'].go)[:3])


def one(i):
    z, a, n = G['z'], G['a'], G['n'][i]
    p, q = z['p'][i], z['truth'][i]
    e1 = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < .9 else np.cross(n, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    X = g @ np.stack([e1, np.cross(n, e1), n])                       # offsets x y z of the piece
    lo = np.rint(p[::-1] - HALF + .5).astype(int)
    O, _ = match.smooth(G['old'].box(lo, 2 * HALF))
    B = ni.map_coordinates(O, (p + X)[:, ::-1].T - lo[:, None], order=3, prefilter=False, mode='nearest')
    Rlo = np.floor(q[::-1]).astype(int) - 42
    C, _ = match.smooth(G['new'].box(Rlo, 85))
    look = lambda s: ni.map_coordinates(C, (q + s + a * X)[:, ::-1].T - Rlo[:, None], order=3, prefilter=False, mode='nearest')
    s = np.zeros(3)
    for k in range(15):
        N = look(s)
        D = [(look(s + d) - look(s - d)) / 1.0 for d in np.eye(3) * 0.5]
        A = np.stack([N, *D, np.ones(len(N))], 1)
        c = np.linalg.lstsq(A, B, rcond=None)[0]
        if c[0] <= 0:
            return i, np.full(3, np.nan), 0, np.full(3, np.nan)
        d = c[1:4] / c[0]
        s = s + np.clip(d, -1, 1)
        if np.abs(s).max() > 4:
            return i, np.full(3, np.nan), 0, np.full(3, np.nan)
        if np.abs(d).max() < 0.004:
            break
    h = []
    for k in (HAND, ~HAND):
        c = np.linalg.lstsq(A[k], B[k], rcond=None)[0]
        h.append(c[1:4] / c[0])
    return i, q + s, np.corrcoef(N, B)[0, 1], (h[0] - h[1]) / 2


if __name__ == '__main__':
    for s in sys.argv[1:] or SEGMENTS:
        t0, z = time.time(), truth(s)
        k = np.flatnonzero(z['kept'])
        out, r, h = np.full((len(z['kept']), 3), np.nan), np.zeros(len(z['kept'])), np.full((len(z['kept']), 3), np.nan)
        there(H / f'pack/test_old_{s}', H / f'pack/test_new_{s}')
        with Pool(int(os.environ.get('WORKERS', 4)), start, (s,)) as pool:
            for i, q, x, y in pool.imap_unordered(one, k.tolist(), 8):
                out[i], r[i], h[i] = q, x, y
        np.savez(H / f'out/patch_{s}.npz', found=out, height=r, noise=h)
        e, n = out[k] - z['truth'][k], across(s, z)[k]
        print(time.strftime('%T'), s, len(k), 'against the block, 3D', np.nanpercentile(np.linalg.norm(e, axis=1), [50, 90]).round(3), 'across the sheet', np.nanpercentile(np.abs((e * n).sum(1)), [50, 90]).round(3), 'not found', int(np.isnan(e[:, 0]).sum()), 'correlation', np.percentile(r[k], [5, 50]).round(2), 'halves', np.nanmedian(np.linalg.norm(h[k], axis=1)).round(3), f'{time.time() - t0:.0f} s', flush=True)
    print('PATCH_DONE')
