"""fitplaces.py [COUNT]: the places of the fit: blocks of 40 voxels, chosen so that a place costs one chunk of the old volume and one or two of the new one.
Half of them lie anywhere on papyrus, half evenly over heights and rings. None is closer than 128 voxels to a test point (164 to the cubes the test points of the other 12 scrolls are drawn from)."""
import json
import sys

import numpy as np

import match
from pack import Pack, chunks, layout
from places import V, strata
from sets import SCROLLS, SEGMENTS, load
from work import WORK as H

FHALF, FREACH = 20, 4


def main():
    count, jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4000, {}
    match.EDGE = 5
    for s in SCROLLS:
        z, T = np.load(H / f'places/{s}.npz'), load(s)['ours']
        (no, so, uo), (nn, sn, un) = layout(V, s, 'old'), layout(V, s, 'new')
        a = np.diag(T.go)[:3][::-1]
        small = Pack(H / f'pack/L5old_{s}', keep=2000).whole()
        good = small > int(z['threshold5'])
        for ax in range(3):
            good &= np.roll(small, 1, ax) > 0
            good &= np.roll(small, -1, ax) > 0
        good[[0, -1]] = good[:, [0, -1]] = good[:, :, [0, -1]] = False
        n = (np.array(small.shape) // 2 * 2).tolist()
        cell = good[:n[0], :n[1], :n[2]].reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).sum((1, 3, 5)) >= 6
        c = np.argwhere(cell)
        c = c[(c > 0).all(1) & (c < so // 64 - 1).all(1)]
        rng = np.random.default_rng([2612, SCROLLS.index(s)])
        k = strata(c[:, 0], np.hypot(*(c[:, 1:] - c[:, 1:].mean(0)).T), 40, 12)
        w = 1 / np.bincount(k, minlength=480)[k]
        want = min(count, len(c))
        pick = np.unique(np.r_[rng.choice(len(c), want // 2, replace=False), rng.choice(len(c), want // 2, replace=False, p=w / w.sum())])
        centre, far = (z['p'][:, ::-1], 128) if s in SEGMENTS else (z['corner'] * 64 + 64., 164)
        lo, old, new = [], set(), set()
        for cz in c[pick]:
            best = None
            for _ in range(60):
                l = cz * 64 + rng.integers(0, 25, 3)
                box = match.region(T((l + FHALF - .5)[None, ::-1])[:, ::-1], a, FHALF, FREACH)
                m = len(chunks(*box, nn, sn))
                if best is None or m < best[0]:
                    best = m, l, box
                if m <= 1:
                    break
            m, l, box = best
            if np.abs(centre - (l + FHALF - .5)).max(1).min() < far:
                continue
            lo.append(l)
            old.update(chunks(l, 2 * FHALF, no, so))
            new.update(chunks(*box, nn, sn))
        np.savez(H / f'places/fit_{s}.npz', fit_lo=np.array(lo))
        for t, d, u in (('old', old, uo), ('new', new, un)):
            np.save(H / f'places/fit_{t}_{s}.npy', np.array(sorted(d), np.int32))
            jobs[f'fit_{t}_{s}'] = dict(url=u + '/0', chunks=str(H / f'places/fit_{t}_{s}.npy'))
        print(s, 'cells', len(c), 'places', len(lo), 'chunks', len(old), len(new), flush=True)
    (H / 'places/jobs2.part').write_text(json.dumps(jobs, indent=1))
    (H / 'places/jobs2.part').rename(H / 'places/jobs2.json')
    print('FITPLACES_DONE')


if __name__ == '__main__':
    main()
