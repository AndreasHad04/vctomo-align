"""more.py FILES COUNT[:SCROLL=COUNT...] NAME SCROLL ...: further places for the fit where the fit still misses most (its own left out places say where), one at most in every cell of 128 voxels.
None is closer than 128 voxels to a test point. FILES is the folder of the first fit. Writes places/NAME_SCROLL.npz and the list of chunks."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import match
from fitplaces import FHALF
from pack import Pack, chunks, layout
from places import V
from sets import SCROLLS, load
from work import WORK as H, file_of, now

REACH = 3


def main():
    folder, count = Path(sys.argv[1]), sys.argv[2]
    name = sys.argv[3]
    special = dict(x.split('=') for x in count.split(':')[1:])
    count, jobs = int(count.split(':')[0]), {}
    match.EDGE = 5
    for s in sys.argv[4:]:
        want = int(special.get(s, count))
        z, T = np.load(H / f'places/{s}.npz'), now().Transform(file_of(folder, s))
        cv = np.load(H / f'out/cv_{s}.npz')
        (no, so, uo), (nn, sn, un) = layout(V, s, 'old'), layout(V, s, 'new')
        a = np.diag(load(s)['ours'].go)[:3][::-1]
        small = Pack(H / f'pack/L5old_{s}', keep=2000).whole()
        good = small > int(z['threshold5'])
        for ax in range(3):
            good &= np.roll(small, 1, ax) > 0
            good &= np.roll(small, -1, ax) > 0
        good[[0, -1]] = good[:, [0, -1]] = good[:, :, [0, -1]] = False
        n = (np.array(small.shape) // 2 * 2).tolist()
        c = np.argwhere(good[:n[0], :n[1], :n[2]].reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).sum((1, 3, 5)) >= 6)
        c = c[(c > 0).all(1) & (c < so // 64 - 1).all(1)]
        mid = (c * 64 + 32)[:, ::-1].astype(float)
        e = np.minimum(np.linalg.norm(cv['sheet'], axis=1), 1.5)
        d, i = cKDTree(cv['p']).query(mid, k=12)
        near = np.sqrt((e[i] ** 2).mean(1))                        # how far off the fit is round here
        inside = d[:, 3] < 900                                      # nothing where no match was ever found
        w = np.where(inside, np.maximum(near - 0.04, 0.01), 0)
        rng = np.random.default_rng([99, SCROLLS.index(s), len(cv['p'])])
        order = np.argsort(-np.log(rng.random(len(c))) / np.maximum(w, 1e-12))
        order = order[w[order] > 0]
        test, far = (z['p'], 128) if 'segment' in z else (z['corner'][:, ::-1] * 64 + 64., 164)
        used = {tuple(x) for x in (cv['p'] // 128).astype(int)}
        lo, old, new = [], set(), set()
        tree = cKDTree(test)
        close = tree.query(mid, p=np.inf)[0] < far + 32
        for k in order:
            q = tuple((mid[k] // 128).astype(int))
            if q in used or close[k]:
                continue
            l = c[k] * 64 + rng.integers(0, 25, (24, 3))
            t = T((l + FHALF - .5)[:, ::-1])[:, ::-1]
            box = [match.region(x[None], a, FHALF, REACH) for x in t]
            m = [len(chunks(*b, nn, sn)) for b in box]
            j = int(np.argmin(m))
            used.add(q)
            lo.append(l[j])
            old.update(chunks(l[j], 2 * FHALF, no, so))
            new.update(chunks(*box[j], nn, sn))
            if len(lo) == want:
                break
        lo = np.array(lo)
        assert np.abs((lo + FHALF - .5)[:, None, ::-1] - test[None]).max(2).min() >= far - 1 if len(lo) * len(test) < 4e6 else True
        np.savez(H / f'places/{name}_{s}.npz', fit_lo=lo)
        for w2, x, u in (('old', old, uo), ('new', new, un)):
            np.save(H / f'places/{name}_{w2}_{s}.npy', np.array(sorted(x), np.int32))
            jobs[f'{name}_{w2}_{s}'] = dict(url=u + '/0', chunks=str(H / f'places/{name}_{w2}_{s}.npy'))
        print(s, len(lo), 'places, error round them', np.median(near[[np.flatnonzero((c == x // 64).all(1))[0] for x in lo[:200]]]).round(2), 'against', np.median(near[inside]).round(2), 'chunks', len(old), len(new), flush=True)
    json.dump(jobs, open(H / f'places/jobs_{name}.json', 'w'), indent=1)
    print('MORE_DONE')


if __name__ == '__main__':
    main()
