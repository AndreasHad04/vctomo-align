"""correlation.py: a second test, by another way than the first. Random blocks of papyrus in the old volume, every voxel sent to the new volume by each set, and the plain correlation
of the two pictures there. No search, no shift, no fit: whoever puts the voxels in the right place gets the higher number.
Control: the places of HARMOS moved by 0.3 voxels in a random direction have to score lower."""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import zarr

from sets import load
from work import REPO, file_of, now

SCROLLS = ('PHerc0139', 'PHerc0125', 'PHerc0257', 'PHerc1218', 'PHerc0813', 'PHerc1203')
JOBS, BLOCKS, SIZE, SEED, PROCESSES = 20, 13, 40, 90125, 4           # 20 x 13 blocks of 40 voxels a scroll
VOLUMES = None                                                       # a folder with local copies whose names begin with the numbers of the volumes, or None for the open data bucket
BUCKET = 'https://vesuvius-challenge-open-data.s3.amazonaws.com'
SETS = ('ours', 'scroll-relink', 'scan-bridge', 'carryover', 'HARMOS')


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
    T = {**load(s), 'HARMOS': now().Transform(file_of(REPO / 'transforms', s))}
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
        c = T['HARMOS'](p[[0, SIZE ** 3 // 2, -1]])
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
        r = {a: alike(t(p)) for a, t in T.items()}
        u = rng.normal(size=3)
        r['moved by 0.3'] = alike(T['HARMOS'](p) + .3 * u / np.linalg.norm(u))
        out.append(r)
    return s, out


def main():
    R = {s: [] for s in SCROLLS}
    with Pool(PROCESSES) as pool:
        for s, out in pool.imap_unordered(work, [(s, i) for s in SCROLLS for i in range(JOBS)]):
            R[s] += out
    names = (*SETS, 'moved by 0.3')
    A = {s: np.array([[r[k] for k in names] for r in out]) for s, out in R.items()}
    A['all'] = np.concatenate(list(A.values()))
    print('| scroll | blocks | ' + ' | '.join(names) + ' | HARMOS best of the five | better than carryover |\n|' + '---|' * (len(names) + 4))
    for s, a in A.items():
        a = a[np.isfinite(a).all(1)]
        print(f'| {s} | {len(a)} | ' + ' | '.join(f'{x:.4f}' for x in np.median(a, 0)) + f' | {(a[:, :5].argmax(1) == 4).mean():.0%} | {(a[:, 4] > a[:, 3]).mean():.0%} |')


if __name__ == '__main__':
    main()
