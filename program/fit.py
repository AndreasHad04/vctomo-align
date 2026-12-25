"""fit.py OUT SCROLL ...: fits the new transform of a scroll on all places of the fit, states the error on places left out (5 folds), and writes OUT/SCROLL/NEW-to-OLD/transform.json for align.py.
Every place was measured in two ways, as a block (normalised correlation, where the strong sheets decide) and by phase correlation (every direction and every fineness counts the same).
In the old volumes the two differ by 0.05 to 0.3 voxels, because every direction of the texture is displaced by itself. The map for points aims at the middle of both,
the one that knows the normal of the sheet aims at the block.
Nothing here reads a test point."""
import base64
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

import model as M
import viewfit as Q
from fitdata import Place, both
from rest import Rest
from sets import SCROLLS, ours_dir
from work import WORK as H, now

J, UNIT = 24, 0.004
REST = dict(h=300, stiff=0.01, small=0.004, up=3)


def setup(s, p):
    r = np.hypot(*(p[:, :2] - (np.array(M.V[s, 'old']['shape'][:0:-1]) - 1) / 2).T)
    S = Q.Setup(s, np.percentile(r, 99.7), M.V[s, 'old']['shape'][0], J=J, zspan=(p[:, 2].min(), p[:, 2].max()), drift=2000)
    return S, Rest(p.min(0) - 50, p.max(0) + 50, **REST)


def export(S, R, c, P):
    """one set of tables in the form align.py reads"""
    nb, ns, nu = S.nb, len(S.sk), len(S.uk)
    r5, parts = lambda v: np.round(v, 4).tolist(), {}
    for b, part in enumerate(('across', 'along')):
        k, parts[part] = 3 * S.m + b * S.k, {}
        for name, n1, n2 in (('turn', ns, nu), ('still', ns, 7), ('deep', ns, 4), ('late', 1, nu)):
            v = c[k:k + n1 * n2].reshape(n1, n2)
            parts[part][name] = r5(v[0] if name == 'late' else v)
            k += n1 * n2
        parts[part]['moves'] = r5(c[k:k + len(S.sd) * len(S.dk) * 3].reshape(len(S.sd), len(S.dk), 3))
    if P:
        parts['jump'] = dict(radius=P.rk.tolist(), shift=r5(-P.v.reshape(len(P.rk), len(P.uk), 3)))
    v = np.clip(np.rint(R.v.reshape(*R.n, 3) / -UNIT), -32000, 32000).astype('<i2')
    return dict(smooth=np.stack([c[a * S.m:a * S.m + nb] for a in range(3)], 1).round(6).tolist(), drift=r5(np.stack([c[a * S.m + nb:(a + 1) * S.m] for a in range(3)], 1)), **parts,
                rest=dict(corner=R.lo.tolist(), step=R.h, nodes=R.n.tolist(), unit=UNIT, shift=base64.b64encode(zlib.compress(v.tobytes(), 9)).decode()))


def main():
    out, table = Path(sys.argv[1]), json.load(open(H / 'out/facing.json'))
    for s in sys.argv[2:] or SCROLLS:
        t0 = time.time()
        p0, n, block, phase = both(s)
        p = M.mend(p0, s)
        f, turns = M.fold(p), M.V[s, 'old']['meta_um'] == 8.64
        S, R = setup(s, p)
        S.sk, S.zk, S.sd, S.dk = (np.round(v, 1) for v in (S.sk, S.zk, S.sd, S.dk))   # as written to the file
        R.lo = np.round(R.lo, 1)
        fine = dict(version=2, centre=S.c.tolist(), missing_slices=M.MISSING.get(s, []), pitch=S.pitch, sense=S.sign, height=S.height, overlap=S.ramp, views=2 * S.J, s=S.sk.tolist(), z=S.zk.tolist(), joint=S.sd.tolist(), floors=S.dk.tolist(), facing=table)
        mine, left = {}, {}
        for part, F, d in (('point', lambda: Q.Fast(S, p), (block + phase) / 2 - p), ('sheet', lambda: Q.Facing(S, p, n, table), block - p)):
            F, e = F(), np.zeros_like(d)
            c, q, w = F.solve(d)
            for i in range(5):                                                 # the places left out are in none of the steps
                t = f == i
                _, g, _ = F.solve(d, ~t, w, 2)
                if turns:
                    g = g - Place(S, p).fit(p[~t], g[~t])(p)
                e[t] = g[t] - R.fit(p[~t], g[~t])(p[t])
            P = Place(S, p).fit(p, q) if turns else None
            if P:
                q = q - P(p)
            R.fit(p, q)
            mine[part], e1, e2 = p + d + q - R(p), e + p + d - block, e + p + d - phase
            left.update({part: e, part + '_block': e1, part + '_phase': e2})
            r3 = lambda e: [round(float(x), 3) for x in np.percentile(np.linalg.norm(e, axis=1), [50, 90])]
            print(f'{s} {part} left out, {len(p)} places: median/90% to its aim {r3(e)}, to the block {r3(e1)}, to the phase {r3(e2)}', flush=True)
            fine[part] = dict(export(S, R, c, P), left_out=dict(places=len(p), block=r3(e1), phase=r3(e2)))
        np.savez(H / f'out/cv_{s}.npz', p=p0, e=left['point'], block=block, phase=phase, **left)
        src = ours_dir(s)
        t = json.loads((src / 'transform.json').read_text())
        t['fit']['fine'] = fine
        o = out / s / src.name
        o.mkdir(parents=True, exist_ok=True)
        (o / 'transform.json').write_text(json.dumps(t))
        T = now().Transform(o / 'transform.json')
        for part, nn in (('point', None), ('sheet', n)):
            t1 = time.time()
            g = T(p0, False, nn)
            t1 = (time.time() - t1) / len(p) * 1e6
            b = T(g, True, nn)
            print(f"   {part}: the file and the fit differ by {np.abs(g - mine[part]).max():.4f} at most, there and back {np.percentile(np.linalg.norm(b - p0, axis=1), [50, 99, 100]).round(4)}, {t1:.0f} s for a million points", flush=True)
        print(f"   {(o / 'transform.json').stat().st_size / 1e3:.0f} kB, {time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
