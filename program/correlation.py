"""correlation.py [NAME=FOLDER ...]: a check without any search. Random blocks of papyrus in the old volume, every voxel sent to the new volume by our files of December 24 and of December 25 (HARMOS),
and the plain correlation of the two pictures there. No shift, no fit: the nearer the voxels come to their place, the higher the number.
Control: the places of December 25 moved by 0.3 voxels in a random direction. A folder of your own is read as in score.py."""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import zarr

from sets import beside, december24
from work import REPO, file_of, now

SCROLLS = ('PHerc0139', 'PHerc0125', 'PHerc0257', 'PHerc1218', 'PHerc0813', 'PHerc1203')
JOBS, BLOCKS, SIZE, SEED, PROCESSES = 20, 13, 40, 90125, 4           # 20 x 13 blocks of 40 voxels a scroll
VOLUMES = None                                                       # a folder with local copies whose names begin with the numbers of the volumes, or None for the open data bucket
BUCKET = 'https://vesuvius-challenge-open-data.s3.amazonaws.com'
MORE = dict(a.split('=', 1) for a in sys.argv[1:])
NAMES = ('December 24', 'December 25', 'moved by 0.3', *MORE)


def volumes(s):
    """old and new volume, and the first and last slice of the new one that is there"""
    names = {d['which']: d['name'] for d in json.load(open(Path(__file__).parent / 'volumes.json')) if d['scroll'] == s}
    if VOLUMES is None:
        old, new = (zarr.open_array(f'{BUCKET}/{s}/volumes/{names[k]}/0', mode='r') for k in ('old', 'new'))
        return old, new, 0, new.shape[0]
    a, b = (next(Path(VOLUMES).glob(names[k][:14] + '*')) / '0' for k in ('old', 'new'))
    old, new = zarr.open(str(a), mode='r'), zarr.open(str(b), mode='r')
    d = sorted(int(x.name) for x in b.iterdir() if x.name.isdigit())
    return old, new, d[0] * new.chunks[0], (d[-1] + 1) * new.chunks[0]


def work(job):
    s, i = job
    rng, out, t0 = np.random.default_rng([SEED, i, sum(map(ord, s))]), [], time.time()
    old, new, first, last = volumes(s)
    T = {'December 24': december24(s), 'December 25': now().Transform(file_of(REPO / 'transforms', s)), **{a: beside(f, s) for a, f in MORE.items()}}
    f = old.shape[0] / new.shape[0]
    low, high = max(200, int(first * f)), min(old.shape[0] - 300, int(last * f))
    for _ in range(6000):
        if len(out) >= BLOCKS or time.time() - t0 > 420:
            break
        z, y, x = int(rng.integers(low, high)), int(rng.integers(300, old.shape[1] - 340)), int(rng.integers(300, old.shape[2] - 340))
        b = np.asarray(old[z:z + SIZE, y:y + SIZE, x:x + SIZE]).astype(np.float32)
        if (b == 0).mean() > .02 or b.std() < 12 or np.percentile(b, 75) < 70:           # no papyrus
            continue
        p = np.stack(np.meshgrid(*[np.arange(k, k + SIZE) for k in (z, y, x)], indexing='ij'), -1).reshape(-1, 3)[:, ::-1].astype(float)
        c = T['December 25'](p[[0, SIZE ** 3 // 2, -1]])
        lo, hi = np.floor(c.min(0) - 12).astype(int), np.ceil(c.max(0) + 12).astype(int)
        if (lo < 0).any() or (hi[::-1] >= np.array(new.shape)).any():
            continue
        v = np.asarray(new[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]).astype(np.float32)
        if (v == 0).mean() > .05:
            continue
        e = b.ravel() - b.mean()

        def alike(q):
            """correlation of the block with the new volume read at q, straight lines between the voxels"""
            j = np.floor(q - lo).astype(int)
            t, m = (q - lo - j).astype(np.float32), 0
            if (j < 0).any() or (j[:, ::-1] + 1 >= np.array(v.shape)).any():
                return float('nan')
            for k in np.ndindex(2, 2, 2):
                m = m + np.prod(np.where(k, t, 1 - t), 1) * v[j[:, 2] + k[2], j[:, 1] + k[1], j[:, 0] + k[0]]
            m = m - m.mean()
            return float((m * e).sum() / np.sqrt((m * m).sum() * (e * e).sum()))
        r = {a: alike(t(p)) if t else float('nan') for a, t in T.items()}
        u = rng.normal(size=3)
        r['moved by 0.3'] = alike(T['December 25'](p) + .3 * u / np.linalg.norm(u))
        out.append(r)
    return s, out


def main():
    december24(SCROLLS[0])                                               # fetches the older files once, before the workers need them
    R = {s: [] for s in SCROLLS}
    with Pool(PROCESSES) as pool:
        for s, out in pool.imap_unordered(work, [(s, i) for s in SCROLLS for i in range(JOBS)]):
            R[s] += out
    A = {s: np.array([[r[k] for k in NAMES] for r in out]) for s, out in R.items()}
    A['all'] = np.concatenate(list(A.values()))
    print('Correlation of the two pictures, median over the blocks\n\n| scroll | blocks | ' + ' | '.join(NAMES) + ' | blocks on which December 25 is above December 24 |\n|' + '---|' * (len(NAMES) + 3))
    for s, a in A.items():
        a = a[np.isfinite(a[:, :3]).all(1)]
        print(f'| {s} | {len(a)} | ' + ' | '.join(f'{x:.4f}' if np.isfinite(x) else 'no file' for x in np.nanmedian(a, 0)) + f' | {(a[:, 1] > a[:, 0]).mean():.0%} |')


if __name__ == '__main__':
    main()
