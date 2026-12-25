"""Reads transform files between the old and the new volumes and applies them the way they are meant.
Points are (n, 3), x y z, voxel centres on whole numbers. set(p) goes from the old volume to the new one, set(p, True) back.

The search of the test (measure.py) starts from four published sets: ours of December 24, scroll-relink, scan-bridge and carryover (getsets.py all fetches them). They are read as data."""
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from work import WORK, module, now

SCROLLS = 'PHerc0009B PHerc0125 PHerc0139 PHerc0175B PHerc0191 PHerc0211 PHerc0257 PHerc0268 PHerc0343 PHerc0343P PHerc0358 PHerc0483A PHerc0490A PHerc0490B PHerc0813 PHerc0814 PHerc1203 PHerc1218 PHerc1447'.split()
SEGMENTS = 'PHerc0009B PHerc0139 PHerc0211 PHerc0343 PHerc0343P PHerc0814 PHerc1447'.split()
NAMES = ('ours', 'scroll-relink', 'scan-bridge', 'carryover')        # the starting places, ours: the files of December 24, 2026


def times(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


def full(m):
    return np.vstack([np.asarray(m, float)[:3], [0, 0, 0, 1]])


class Matrix:
    """transformation_matrix takes x y z of the new volume to the old one"""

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
    """a jump once per turn, on a spiral surface"""
    a = np.arctan2(p[:, 1] - h['centre'][1], p[:, 0] - h['centre'][0]) / (2 * np.pi)
    u = p[:, 2] / h['pitch'] - h['sign'] * a - h['phase']
    lo, hi = h.get('turns', (-np.inf, np.inf))
    return (u - np.clip(np.floor(u), lo, hi) - 0.5)[:, None] * np.asarray(h['step'], float)


class Jump:
    """matrix, bend, and a jump once per turn that stands in a second file .info.json. The way old to new uses the inverse parts of the same two files."""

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
    return dict(zip(NAMES, (ours, Matrix(one(root / f'scroll-relink/{scroll}-{new}-to-*/transform.json')), Matrix(one(root / f'scan-bridge/{scroll}/*/transform.json')), Jump(one(root / f'carryover/{scroll}_{new}-to-*.json')))))


def ours_dir(scroll):
    root = WORK / 'sets'
    return Path(one(root / f'ours/{scroll}/*/transform.json')).parent


def december24(scroll):
    """our files of December 24, 2026, with the align.py of that day. The first call fetches them (getsets.py)"""
    if not (WORK / 'sets/ours/align.py').exists() or not glob.glob(str(WORK / f'sets/ours/{scroll}/*/transform.json')):
        subprocess.run([sys.executable, str(Path(__file__).parent / 'getsets.py')], check=True)
    return module(WORK / 'sets/ours/align.py').Transform(ours_dir(scroll) / 'transform.json')


def beside(folder, scroll):
    """the file for a scroll in any folder of transforms, or None. It is found as SCROLL/PAIR/transform.json, SCROLL/transform.json, SCROLL-PAIR/transform.json or SCROLL_PAIR.json"""
    for pattern in (f'{scroll}/*/transform.json', f'{scroll}/transform.json', f'{scroll}[-_]*/transform.json', f'{scroll}.json', f'{scroll}[-_]*.json'):
        f = [x for x in sorted(Path(folder).glob(pattern)) if not x.name.endswith('.info.json')]
        if f:
            break
    else:
        return None
    t = json.loads(f[0].read_text())
    fit = t.get('fit')
    fine = fit.get('fine') if isinstance(fit, dict) else None
    if fine and fine.get('version') != 2:
        return module(WORK / 'sets/ours/align.py').Transform(f[0])
    if Path(str(f[0]).removesuffix('.json') + '.info.json').exists():
        return Jump(f[0])
    return now().Transform(f[0])                                         # the format of volume-registration, with our record or without
