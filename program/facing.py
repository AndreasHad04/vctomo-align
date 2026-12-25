"""facing.py: how much the texture of a papyrus sheet faces the views of the scan, by the angle between the view and the normal of the sheet, and by the slope of the sheet.
The mean over the spectra of all matched blocks of the fit (moments.py), 9 angles from 5 to 85 degrees, 7 slopes. Writes out/facing.json."""
import glob
import json
import os

import numpy as np

from work import WORK as H

BINS, EDGE = 18, np.array([0, .1, .2, .3, .45, .6, .8, 1.001])
MID = (np.arange(BINS) + 0.5) * np.pi / BINS


def spectra(s):
    """spectrum and sheet normal of every matched place of a scroll"""
    z, m = np.load(H / f'out/fit_{s}.npz'), np.load(H / f'out/mom_fit_{s}.npz')['mom']
    k = (z['corr'][:, 0] > .5) & (z['top'][:, 0] - z['second'][:, 0] > .1) & np.isfinite(z['halves']).all((1, 2)) & np.isfinite(m).all((1, 2))
    return m[k], z['sheet'][k]


def turned(mom, n):
    """moments with the angle counted from the normal of the sheet, -85 to 85 degrees"""
    m = mom.copy()
    m[:, :, [0, 2]] = np.maximum(m[:, :, [0, 2]], 0)
    m /= m[:, :, 0].sum(1)[:, None, None]
    x = (np.arctan2(n[:, 1], n[:, 0])[:, None] + MID[None] - np.pi / 2) / np.pi * BINS - .5
    i, r = np.floor(x).astype(int), np.arange(len(m))[:, None]
    t = (x - i)[..., None]
    part = lambda i: m[r, i % BINS] * np.stack([np.ones(i.shape), np.where((i // BINS) % 2 == 0, 1, -1), np.ones(i.shape)], -1)
    out = part(i) * (1 - t) + part(i + 1) * t
    out[..., 1] *= np.where(n[:, 2] < 0, -1, 1)[:, None]
    return out


def main():
    L = []
    for f in sorted(glob.glob(str(H / 'out/mom_fit_*.npz'))):
        m, n = spectra(os.path.basename(f)[8:-4])
        L.append((turned(m, n), np.abs(n[:, 2])))
    m, a = np.concatenate([x[0] for x in L]), np.concatenate([x[1] for x in L])
    i = np.digitize(a, EDGE[1:-1])
    t = np.array([m[i == j].mean(0) for j in range(len(EDGE) - 1)]) * BINS
    t = (t + t[:, ::-1])[:, BINS // 2:] / 2
    out = dict(slope=[round(float(a[i == j].mean()), 3) for j in range(len(EDGE) - 1)], angle=list(range(5, 90, 10)), across=t[..., 0].round(3).tolist(), mixed=t[..., 1].round(3).tolist(), along=t[..., 2].round(3).tolist())
    json.dump(out, open(H / 'out/facing.json', 'w'))
    print(len(m), 'blocks of', len(L), 'scrolls'), print(json.dumps(out))


if __name__ == '__main__':
    main()
