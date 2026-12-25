"""place12.py: the test points of the scrolls without segments: in the middle of every drawn cube one random voxel that is papyrus (value above the middle of papyrus, not air).
Then the list of chunks of the new volume that the search round them needs."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter

import match
from pack import Pack, chunks, layout
from places import HALF, REACH, V, otsu
from sets import SCROLLS, SEGMENTS, load
from work import WORK as H

jobs = {}
for s in SCROLLS:
    if s in SEGMENTS:
        continue
    rng, T = np.random.default_rng([12250, SCROLLS.index(s)]), load(s)
    P, z = Pack(H / f'pack/test_old_{s}'), dict(np.load(H / f'places/{s}.npz'))
    nn, sn, un = layout(V, s, 'new')
    a = np.diag(T['ours'].go)[:3][::-1]
    mid = np.array([gaussian_filter(P.box(c * 64, 128).astype(np.float32), 1)[32:96, 32:96, 32:96] for c in z['corner']])
    t = otsu(np.rint(mid[mid > 0]).astype(np.uint8))
    least = (t + mid[mid > t].mean()) / 2
    p, new = [], set()
    for i, (c, m) in enumerate(zip(z['corner'], mid)):
        k = np.argwhere(m > least)
        if len(k) == 0:
            continue
        x = (c * 64 + 32 + k[rng.integers(len(k))])[::-1].astype(float)
        q = np.array([f(x[None])[0] for f in T.values()])
        new.update(chunks(*match.region(np.r_[q, q[:1] + np.eye(3)[len(p) % 3]][:, ::-1], a, HALF, REACH), nn, sn))
        p.append(x)
    z.update(p=np.array(p), threshold0=t, least=least)
    np.savez(H / f'places/{s}.npz', **z)
    np.save(H / f'places/test_new_{s}.npy', np.array(sorted(new), np.int32))
    jobs[f'test_new_{s}'] = dict(url=un + '/0', chunks=str(H / f'places/test_new_{s}.npy'))
    print(s, 'air to papyrus at', t, 'points above', round(float(least)), len(p), 'chunks', len(new), flush=True)
json.dump(jobs, open(H / 'places/jobs3.json', 'w'), indent=1)
print('PLACE12_DONE')
