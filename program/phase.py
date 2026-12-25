"""phase.py SCROLL ...: the place of every kept test point measured a second time in another way, so that no set is favoured by the way we match.
Phase correlation (every wave counts the same, however strong) of the two blocks under a Hann window, waves shorter than about 5 voxels damped, repeated until nothing is left to move.
Writes out/phase_SCROLL.npz."""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import fft

import match
from pack import Pack, there
from places import HALF
from sets import SCROLLS, load
from table import truth
from work import WORK as H

N, G = 2 * HALF, {}
w = np.hanning(N + 2)[1:-1]
WIN = (w[:, None, None] * w[None, :, None] * w[None, None, :]).astype(np.float32)
k = fft.fftfreq(N)
LOW = np.exp(-(k[:, None, None] ** 2 + k[None, :, None] ** 2 + fft.rfftfreq(N)[None, None, :] ** 2) / (2 * 0.18 ** 2)).astype(np.float32)
I = np.indices((N,) * 3)


def shift(a, b):
    """how far b has to be looked up further on to show a, z y x, and the height of the peak over the rest in standard deviations"""
    f = np.conj(fft.rfftn((a - a.mean()) * WIN)) * fft.rfftn((b - b.mean()) * WIN)
    c = fft.irfftn(f / (np.abs(f) + 1e-6) * LOW, a.shape)
    i = np.array(np.unravel_index(c.argmax(), c.shape))
    d = []
    for ax in np.eye(3, dtype=int):
        l, m, h = c[tuple((i - ax) % N)], c[tuple(i)], c[tuple((i + ax) % N)]
        d.append(0.5 * (l - h) / (l - 2 * m + h))
    far = np.max([np.minimum((I[x] - i[x]) % N, (i[x] - I[x]) % N) for x in range(3)], 0) > 4
    return np.where(i > N // 2, i - N, i) + np.array(d), float(c.max() / c[far].std())


def start(s):
    G.update(old=Pack(H / f'pack/test_old_{s}', 24), new=Pack(H / f'pack/test_new_{s}', 48), z=truth(s), a=np.diag(load(s)['ours'].go)[:3][::-1])


def one(i):
    z, a = G['z'], G['a']
    p, q = z['p'][i], z['truth'][i]
    lo = np.rint(p[::-1] - HALF + .5).astype(int)
    B = G['old'].box(lo, N).astype(np.float32)
    at = q[::-1] + a * (lo - p[::-1])
    Rlo = np.floor(at).astype(int) - 9
    C, _ = match.smooth(G['new'].box(Rlo, np.ceil(at + a * N).astype(int) + 10 - Rlo))
    s = np.zeros(3)
    for _ in range(6):
        d, h = shift(B, match.look(C, at + a * s - Rlo, a, N))
        if np.abs(s + d).max() > 4:
            return i, np.full(3, np.nan), h
        s = s + d
        if np.abs(d).max() < 0.004:
            break
    return i, (q[::-1] + a * s)[::-1], h


if __name__ == '__main__':
    for s in sys.argv[1:] or SCROLLS:
        t0, z = time.time(), truth(s)
        k = np.flatnonzero(z['kept'])
        out, h = np.full((len(z['kept']), 3), np.nan), np.zeros(len(z['kept']))
        there(H / f'pack/test_old_{s}', H / f'pack/test_new_{s}')
        with Pool(int(os.environ.get('WORKERS', 4)), start, (s,)) as pool:
            for i, q, x in pool.imap_unordered(one, k.tolist(), 8):
                out[i], h[i] = q, x
        np.savez(H / f'out/phase_{s}.npz', found=out, height=h)
        e = np.linalg.norm(out[k] - z['truth'][k], axis=1)
        print(time.strftime('%T'), s, len(k), 'the two ways differ by', np.nanpercentile(e, [50, 90, 99]).round(3), 'not found', int(np.isnan(e).sum()), 'peak height', np.percentile(h[k], [1, 10, 50]).round(1), f'{time.time() - t0:.0f} s', flush=True)
    print('PHASE_DONE')
