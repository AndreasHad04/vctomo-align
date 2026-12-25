"""moments.py test|fit [SCROLL ...]: from which directions the match of every place gets its information.
The cross spectrum of the two matched blocks is summed over 18 directions of the horizontal wave (10 degrees each). For every direction: power times k_h^2, k_h k_z and k_z^2.
These are the weights with which the views of the scan enter the shift that least squares finds. Writes out/mom_MODE_SCROLL.npz."""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import fft

import match
from fitplaces import FHALF
from pack import Pack, there
from places import HALF
from sets import SCROLLS, load
from work import WORK as H

MODE, BINS = sys.argv[1], 18
G = {}


def start(s, mode):
    z = np.load(H / f'out/{mode}_{s}.npz')
    G.update(old=Pack(H / f'pack/{mode}_old_{s}', 24), new=Pack(H / f'pack/{mode}_new_{s}', 48), z={k: z[k] for k in ('p', 'found', 'status')}, a=np.diag(load(s)['ours'].go)[:3][::-1])
    n = 2 * (HALF if mode == 'test' else FHALF)
    w = np.hanning(n + 2)[1:-1]
    k = 2 * np.pi * fft.fftfreq(n)
    kz, ky, kx = np.meshgrid(k, k, k[:n // 2 + 1], indexing='ij')
    a = np.arctan2(ky, kx)
    flip = np.where((a < 0) | (a >= np.pi), -1.0, 1.0)
    b = np.minimum(((a % np.pi) / np.pi * BINS).astype(int), BINS - 1)
    twice = np.full(kz.shape, 2.0)
    twice[..., 0] = 1
    twice[..., -1] = 1
    h = np.hypot(kx, ky)
    ok = (h > 0) & (np.sqrt(h ** 2 + kz ** 2) < 0.8 * np.pi)
    G.update(n=n, win=(w[:, None, None] * w[None, :, None] * w[None, None, :]).astype(np.float32), bin=b[ok], ok=ok, q=[(twice * v)[ok] for v in (h * h, h * kz * flip, kz * kz)])


def one(i):
    z, n = G['z'], G['n']
    f, p = z['found'][i, 0], z['p'][i]
    if not np.isfinite(f).all():
        return i, np.full((BINS, 3), np.nan)
    lo = np.rint(p[::-1] - n / 2 + .5).astype(int)
    B = G['old'].box(lo, n).astype(np.float32)
    at = f[::-1] + G['a'] * (lo - p[::-1])
    Rlo = np.floor(at).astype(int) - 4
    size = np.ceil(at + G['a'] * n).astype(int) + 5 - Rlo
    C, _ = match.smooth(G['new'].box(Rlo, size))
    N = match.look(C, at - Rlo, G['a'], n)
    W = G['win']
    b, m = (fft.rfftn((x - (x * W).sum() / W.sum()) * W) for x in (B, N))
    c = (np.conj(b) * m).real[G['ok']]
    return i, np.stack([np.bincount(G['bin'], c * q, BINS) for q in G['q']], 1)


if __name__ == '__main__':
    for s in sys.argv[2:] or SCROLLS:
        t0, f = time.time(), H / f'out/mom_{MODE}_{s}.npz'
        if f.exists() and f.stat().st_mtime > (H / f'out/{MODE}_{s}.npz').stat().st_mtime:
            continue
        x = np.load(H / f'out/{MODE}_{s}.npz')['p']
        M = np.zeros((len(x), BINS, 3))
        there(H / f'pack/{MODE}_old_{s}', H / f'pack/{MODE}_new_{s}')
        with Pool(int(os.environ.get('WORKERS', 6)), start, (s, MODE)) as pool:
            for i, m in pool.imap_unordered(one, np.lexsort((x // 64).T).tolist(), 16):
                M[i] = m
        np.savez(f, mom=M)
        print(time.strftime('%T'), s, len(x), f'{time.time() - t0:.0f} s', flush=True)
    print('MOMENTS_DONE')
