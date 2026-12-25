"""phasefit.py NAME [SCROLL ...]: the places of the fit (NAME fit or add1) measured by phase correlation as well, starting from where the block was found. Writes out/phase_NAME_SCROLL.npz"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import match
import phase
from fitplaces import FHALF
from pack import Pack, there
from sets import SCROLLS, load
from work import WORK as H

NAME, G = sys.argv[1], {}
phase.N = N = 2 * FHALF
w = np.hanning(N + 2)[1:-1]
phase.WIN = (w[:, None, None] * w[None, :, None] * w[None, None, :]).astype(np.float32)
k = phase.fft.fftfreq(N)
phase.LOW = np.exp(-(k[:, None, None] ** 2 + k[None, :, None] ** 2 + phase.fft.rfftfreq(N)[None, None, :] ** 2) / (2 * 0.18 ** 2)).astype(np.float32)
phase.I = np.indices((N,) * 3)


def start(s):
    z = np.load(H / f'out/{NAME}_{s}.npz')
    G.update(old=Pack(H / f'pack/{NAME}_old_{s}', 24), new=Pack(H / f'pack/{NAME}_new_{s}', 48), p=z['p'], q=z['found'][:, 0], a=np.diag(load(s)['ours'].go)[:3][::-1])


def one(i):
    p, q, a = G['p'][i], G['q'][i], G['a']
    lo = np.rint(p[::-1] - FHALF + .5).astype(int)
    B = G['old'].box(lo, N).astype(np.float32)
    at = q[::-1] + a * (lo - p[::-1])
    Rlo = np.floor(at).astype(int) - 7
    try:
        C, _ = match.smooth(G['new'].box(Rlo, np.ceil(at + a * N).astype(int) + 8 - Rlo))
    except KeyError:
        Rlo += 3
        C, _ = match.smooth(G['new'].box(Rlo, np.ceil(at + a * N).astype(int) + 5 - Rlo))
    s, h = np.zeros(3), 0
    for _ in range(6):
        d, h = phase.shift(B, match.look(C, at + a * s - Rlo, a, N))
        s = s + d
        if np.abs(s).max() > 3:
            return i, np.full(3, np.nan), h
        if np.abs(d).max() < 0.006:
            break
    return i, (q[::-1] + a * s)[::-1], h


if __name__ == '__main__':
    for s in sys.argv[2:] or SCROLLS:
        f = H / f'out/phase_{NAME}_{s}.npz'
        if f.exists() and f.stat().st_mtime > (H / f'out/{NAME}_{s}.npz').stat().st_mtime:
            continue
        t0, z = time.time(), np.load(H / f'out/{NAME}_{s}.npz')
        k = np.flatnonzero((z['corr'][:, 0] > .5) & (z['top'][:, 0] - z['second'][:, 0] > .1) & np.isfinite(z['halves']).all((1, 2)))
        k = k[np.lexsort((z['p'][k] // 64).T)]
        out, h, lost = np.full(z['p'].shape, np.nan), np.zeros(len(z['p'])), 0
        there(H / f'pack/{NAME}_old_{s}', H / f'pack/{NAME}_new_{s}')
        with Pool(int(os.environ.get('WORKERS', 4)), start, (s,)) as pool:
            for i, q, x in pool.imap_unordered(one, k.tolist(), 16):
                out[i], h[i] = q, x
        np.savez(f, found=out, height=h)
        e = np.linalg.norm(out[k] - z['found'][k, 0], axis=1)
        print(time.strftime('%T'), s, len(k), 'differ by', np.nanpercentile(e, [50, 90]).round(3), 'not found', int(np.isnan(e).sum()), 'height', np.percentile(h[k], [1, 50]).round(), f'{time.time() - t0:.0f} s', flush=True)
    print('PHASEFIT_DONE')
