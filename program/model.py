"""what the scan logs say about every scroll: missing slices, slices per turn, sense of the turn, radii where the joined scans begin and end"""
import json

import numpy as np

from work import HERE

MISSING = dict(PHerc0125=[10486], PHerc0211=[4994, 9988, 14982], PHerc0257=[9492])
V = {(d['scroll'], d['which']): d for d in json.load(open(HERE / 'volumes.json'))}


def mend(p, s):
    p = p.copy()
    z = p[:, 2].copy()
    for first in MISSING.get(s, []):
        p[:, 2] += np.clip(z - first + 1, 0, 1)
    return p


def helix(s):
    """slices per turn and sense of the turn, both from the scan log of the old volume"""
    v = V[s, 'old']
    return (1050.08 if v['meta_um'] == 8.64 else 993.59), (1 if v['scan']['z_end'] < v['scan']['z_start'] else -1)


def seams(s):
    """radii where the part of the detector changes that saw the sample: both sides of the axis, the first scan alone, first and second, second alone"""
    v = V[s, 'new']
    wide = 2528 if V[s, 'old']['meta_um'] == 8.64 else 2208
    a, b = v['cor'], v['rot']
    if s == 'PHerc0268':
        m = b + v['vector'][1]
        return [wide - a, m - wide, a, b - wide, m]
    return [wide - a, b - wide, a]


def radii(s, rmax, step=250, fine=70):
    """knots over the radius: even, and close together at the seams"""
    k = list(np.linspace(0, rmax, max(int(round(rmax / step)), 2) + 1))
    for x in seams(s):
        if x < rmax:
            k = [a for a in k if abs(a - x) > 1.5 * fine] + [x - fine, x, x + fine]
    k = np.array(sorted(set(np.clip(k, 0, rmax))))
    return k[np.r_[True, np.diff(k) > 15]]


def fold(p, k=5, block=128, seed=0):
    """folds by random cells of the volume, so that places close together are left out together"""
    c = (p // block).astype(int)
    h = (c[:, 0] * 73856093 ^ c[:, 1] * 19349663 ^ c[:, 2] * 83492791) + seed
    return np.random.default_rng(seed).integers(0, k, 100003)[h % 100003]
