"""places.py small: writes the list of the small copies (level 5) of the old volumes, fetch them first.
places.py: draws the test points, before anything is measured.
Test: 300 random points on the published segments of 7 scrolls (every bit of area has the same chance), 150 on papyrus of the other 12, spread over heights and radii (seed 1225).
Writes places/SCROLL.npz and the lists of chunks to fetch."""
import json
import sys

import numpy as np
import tifffile

import match
from pack import Pack, chunks, layout
from sets import SCROLLS, SEGMENTS, load
from work import HERE, WORK as H

V = json.load(open(HERE / 'volumes.json'))
HALF, REACH = 32, 8


def otsu(v):
    h = np.bincount(v.ravel(), minlength=256)[1:].astype(float)
    x, w = np.arange(1, 256), h.cumsum()
    m, t = (h * x).cumsum(), (h * x).sum()
    with np.errstate(all='ignore'):
        s = (t * w / w[-1] - m) ** 2 / (w * (w[-1] - w))
    return int(np.nanargmax(s)) + 1


def on_segments(scroll, n, rng):
    P, C = [], []
    for k, d in enumerate(sorted((H / 'mesh' / scroll).iterdir())):
        p = np.stack([tifffile.imread(d / f'{a}.tif') for a in 'xyz'], -1).astype(float)
        ok = (np.isfinite(p) & (p > 0)).all(-1)
        ok = ok[1:, 1:] & ok[:-1, 1:] & ok[1:, :-1] & ok[:-1, :-1]
        P.append((d.name, p))
        c = np.argwhere(ok)
        C.append(np.c_[np.full(len(c), k), c])
    C = np.concatenate(C)
    C = C[rng.choice(len(C), n, replace=False)]
    out, nor, name = [], [], []
    for k, i, j in C:
        g, (u, v) = P[k][1][i:i + 2, j:j + 2], rng.random(2)
        out.append((1 - u) * (1 - v) * g[0, 0] + (1 - u) * v * g[0, 1] + u * (1 - v) * g[1, 0] + u * v * g[1, 1])
        x = np.cross(g[1].mean(0) - g[0].mean(0), g[:, 1].mean(0) - g[:, 0].mean(0))
        nor.append(x / np.linalg.norm(x))
        name.append(P[k][0])
    return np.array(out), np.array(nor), np.array(name)


def strata(z, r, nz, nr):
    """number of the height band and, inside it, of the ring"""
    b = np.minimum(((z - z.min()) / (z.max() - z.min() + 1e-9) * nz).astype(int), nz - 1)
    out = np.zeros(len(z), int)
    for k in range(nz):
        i = np.flatnonzero(b == k)
        out[i[np.argsort(r[i], kind='stable')]] = k * nr + np.arange(len(i)) * nr // max(len(i), 1)
    return out


def main():
    jobs = {1: {}}
    for d in ('places', 'pack', 'out'):
        (H / d).mkdir(parents=True, exist_ok=True)
    if 'small' in sys.argv:
        json.dump({f'L5old_{s}': dict(url=layout(V, s, 'old')[2] + '/5', chunks='all') for s in SCROLLS}, open(H / 'places/jobs0.json', 'w'), indent=1)
        return
    for s in SCROLLS:
        rng, T = np.random.default_rng([1225, SCROLLS.index(s)]), load(s)
        (no, so, uo), (nn, sn, un) = layout(V, s, 'old'), layout(V, s, 'new')
        a = np.diag(T['ours'].go)[:3][::-1]                      # how many new voxels one old voxel is long
        for t in T.values():
            m = t.go[:3, :3]
            assert np.abs(m - np.diag(np.diag(m))).max() < 1.5e-3 and np.abs(np.diag(m)[::-1] - a).max() < 1.5e-3, (s, m)
        small = Pack(H / f'pack/L5old_{s}', keep=2000).whole()
        thr = otsu(small)
        good = small > thr
        for ax in range(3):                                       # nothing at the rim of the mask
            good &= np.roll(small, 1, ax) > 0
            good &= np.roll(small, -1, ax) > 0
        good[[0, -1]] = good[:, [0, -1]] = good[:, :, [0, -1]] = False
        out = dict(threshold5=thr)
        if s in SEGMENTS:
            p, n, name = on_segments(s, 300, rng)
            out.update(p=p, normal=n, segment=name)
            old, new = set(), set()
            for i, x in enumerate(p):
                old.update(chunks(np.rint(x[::-1] - HALF + .5).astype(int), 2 * HALF, no, so))
                q = np.array([t(x[None])[0] for t in T.values()])
                new.update(chunks(*match.region(np.r_[q, q[:1] + np.eye(3)[i % 3]][:, ::-1], a, HALF, REACH), nn, sn))
            jobs[1][f'test_new_{s}'] = dict(url=un + '/0', chunks=new)
        else:
            c = np.argwhere(good)
            mid = c[:, 1:].mean(0)
            k = strata(c[:, 0], np.hypot(*(c[:, 1:] - mid).T), 15, 10)
            c = c[[rng.choice(np.flatnonzero(k == j)) for j in np.unique(k)]]
            corner = np.clip(np.rint((c + rng.random(c.shape)) * 32 / 64 - 1).astype(int), 0, so // 64 - 2)
            out['corner'] = corner
            old = {tuple(x + d) for x in corner for d in np.ndindex(2, 2, 2)}
        jobs[1][f'test_old_{s}'] = dict(url=uo + '/0', chunks=old)
        np.savez(H / f'places/{s}.npz', **out)
        print(s, 'threshold', thr, 'papyrus', round(good.mean(), 3), 'test', 300 if s in SEGMENTS else len(corner), flush=True)
    for i, j in jobs.items():
        for t, d in j.items():
            f = H / f'places/{t}.npy'
            np.save(f, np.array(sorted(d['chunks']), np.int32))
            d['chunks'] = str(f)
        json.dump(j, open(H / f'places/jobs{i}.json', 'w'), indent=1)
    print('PLACES_DONE')


if __name__ == '__main__':
    main()
