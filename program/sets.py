"""The four published sets of transforms between the old and the new volumes (getsets.py fetches them), each applied the way its author describes it.
Points are (n, 3), x y z, voxel centres on whole numbers. set(p) goes from the old volume to the new one, set(p, True) back.
The files of the others are read as data. Nothing of their code is used."""
import glob
import json
from pathlib import Path

import numpy as np

from work import WORK, module

SCROLLS = 'PHerc0009B PHerc0125 PHerc0139 PHerc0175B PHerc0191 PHerc0211 PHerc0257 PHerc0268 PHerc0343 PHerc0343P PHerc0358 PHerc0483A PHerc0490A PHerc0490B PHerc0813 PHerc0814 PHerc1203 PHerc1218 PHerc1447'.split()
SEGMENTS = 'PHerc0009B PHerc0139 PHerc0211 PHerc0343 PHerc0343P PHerc0814 PHerc1447'.split()
NAMES = ('ours', 'scroll-relink', 'scan-bridge', 'carryover')        # ours: the files of December 24, 2026


def times(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


def full(m):
    return np.vstack([np.asarray(m, float)[:3], [0, 0, 0, 1]])


class Matrix:
    """scroll-relink and scan-bridge: transformation_matrix takes x y z of the new volume to the old one, nothing else for these 19 pairs"""

    def __init__(self, file):
        t = json.loads(Path(file).read_text())
        assert not t.get('deformation'), file
        self.back = full(t['transformation_matrix'])
        self.go = np.linalg.inv(self.back)
        self.file, self.t = file, t

    def __call__(self, p, back=False):
        return times(self.back if back else self.go, np.asarray(p, float))


def bend(d, p):
    """thin plate spline of the organisers' format: affine part plus weights times minus the distance"""
    c = np.asarray(d['centre'], float)
    k, u = (np.asarray(d['control_points'], float) - c) / d['scale'], (p - c) / d['scale']
    w, a = np.asarray(d['weights'], float), np.asarray(d['affine'], float)
    out = np.empty_like(u)
    for i in range(0, len(u), 4000):
        v = u[i:i + 4000]
        out[i:i + 4000] = a[0] + v @ a[1:] - np.sqrt(((v[:, None] - k) ** 2).sum(-1)) @ w
    return out


def step(h, p):
    """carryover's jump once per turn, on a spiral surface"""
    a = np.arctan2(p[:, 1] - h['centre'][1], p[:, 0] - h['centre'][0]) / (2 * np.pi)
    u = p[:, 2] / h['pitch'] - h['sign'] * a - h['phase']
    lo, hi = h.get('turns', (-np.inf, np.inf))
    return (u - np.clip(np.floor(u), lo, hi) - 0.5)[:, None] * np.asarray(h['step'], float)


class Carryover:
    """matrix, bend and jump. The way old to new uses the inverse parts that the author fitted and stores in the same two files."""

    def __init__(self, file):
        t, i = json.loads(Path(file).read_text()), json.loads(Path(str(file).removesuffix('.json') + '.info.json').read_text())
        m, d, h = full(t['transformation_matrix']), t.get('deformation'), i.get('helix')
        self.parts = {True: (m, d, h and h['forward']), False: (full(h['inverse']['matrix']) if h else np.linalg.inv(m), d and d['inverse'], h and h['inverse'])}
        self.back, self.go, self.t, self.info, self.file = m, np.linalg.inv(m), t, i, file

    def __call__(self, p, back=False):
        p = np.asarray(p, float)
        m, d, h = self.parts[back]
        return times(m, p) + (bend(d, p) if d else 0) + (step(h, p) if h else 0)


def one(pattern):
    f = [x for x in glob.glob(str(pattern)) if not x.endswith('.info.json')]
    assert len(f) == 1, (pattern, f)
    return f[0]


def load(scroll):
    root = WORK / 'sets'
    ours = module(root / 'ours/align.py').Transform(one(root / f'ours/{scroll}/*/transform.json'))
    ours.back = ours.new_to_old
    ours.go = np.linalg.inv(ours.back)
    new = ours_dir(scroll).name[:14]
    return dict(zip(NAMES, (ours, Matrix(one(root / f'scroll-relink/{scroll}-{new}-to-*/transform.json')), Matrix(one(root / f'scan-bridge/{scroll}/*/transform.json')), Carryover(one(root / f'carryover/{scroll}_{new}-to-*.json')))))


def ours_dir(scroll):
    root = WORK / 'sets'
    return Path(one(root / f'ours/{scroll}/*/transform.json')).parent


def main():
    """are the files read the right way? Every set is applied to the matched points its author gives, and compared with the error he states"""
    norm = lambda e: np.linalg.norm(e, axis=1)
    print('| scroll | relink, stated rms | here | bridge, stated rms | here | carryover, stated held-out median | here on its own points | back | ours stated | here |')
    print('|' + '---|' * 10)
    for s in SCROLLS:
        T = load(s)
        r, b, c, o = (T[k] for k in ('scroll-relink', 'scan-bridge', 'carryover', 'ours'))
        F = lambda t: (np.array(t['fixed_landmarks'], float), np.array(t['moving_landmarks'], float))
        rms = lambda e: np.sqrt((e ** 2).mean())
        f, m = F(r.t)
        rel = [r.t['fit'].get('in_sample_rms', r.t['fit'].get('rms', np.nan)), rms(norm(r(m, True) - f))]
        f, m = F(b.t)
        bri = [b.t['fit']['in_sample_rms'], rms(norm(b(m, True) - f))]
        f, m = F(c.t)
        car = [c.info['error']['median'], np.median(norm(c(m, True) - f)), np.median(norm(c(f) - m))]
        h = np.genfromtxt(WORK / f'sets/ours/holdout/{s}.csv', delimiter=',', skip_header=1)
        our = [np.median(h[:, 7]), np.median(norm(o(h[:, :3]) - h[:, 3:6]))]
        print('|', s, '|', ' | '.join(f'{x:.3f}' for x in rel + bri + car + our), '|')


if __name__ == '__main__':
    main()
