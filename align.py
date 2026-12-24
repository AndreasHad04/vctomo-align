"""Moves a segment between an old volume and the new reconstruction of the same scroll.

    python align.py transform.json my_segment out            old volume to new volume
    python align.py transform.json my_segment out --back     new volume to old volume
    python align.py transform.json --point 4000 3500 9000    one point, x y z

my_segment is a tifxyz folder (x.tif, y.tif, z.tif, meta.json), an .obj file, or a folder with many of them,
in full resolution voxels.
transform.json is in the format of villa/foundation/volume-registration (schema 1.3.0, matrix and bend)."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


class Transform:
    def __init__(self, file):
        t = json.loads(Path(file).read_text())
        self.new_to_old = np.vstack([t['transformation_matrix'], [0, 0, 0, 1]])
        self.bend = t.get('deformation')
        self.fine = t.get('fit', {}).get('fine')

    def __call__(self, p, back=False):
        """moves points (n, 3), x y z: old to new, with back new to old"""
        p = np.asarray(p, float)
        if self.fine:
            return self.to_old(p) if back else self.to_new(p)
        m = self.new_to_old if back else np.linalg.inv(self.new_to_old)
        q = p @ m[:3, :3].T + m[:3, 3]
        if self.bend:
            q += spline(self.bend if back else self.bend['inverse'], p)
        return q

    def to_new(self, p):
        e = self.fine
        m = np.array(e['old_to_new'])
        a = mended(p, e)
        q = a @ m[:, :3].T + m[:, 3]
        return q + cubic(a, e['centre']) @ np.array(e['cubic']).T if 'cubic' in e else q

    def to_old(self, q):
        m = self.new_to_old[:3]
        p = q @ m[:, :3].T + m[:, 3]
        for _ in range(8):
            p -= (self.to_new(p) - q) @ m[:, :3].T
        return p


def mended(p, e):
    """a place of the old volume without the faults of its scan: missing slices, and the spiral of the 8.64 um scans"""
    p = np.array(p, float)
    z = p[:, 2].copy()
    for first in e['missing_slices']:
        p[:, 2] += np.clip(z - first + 1, 0, 1)
    if 'spiral' in e:
        s = e['spiral']
        turn = (np.arctan2(p[:, 1] - e['centre'][1], p[:, 0] - e['centre'][0]) / (2 * np.pi) - z / s['period'] - s['phase']) % 1
        p[:, 2] += s['height'] * (np.where(turn < 1 - s['fall'], turn / (1 - s['fall']), (1 - turn) / s['fall']) - 0.5)
    return p


def cubic(p, centre):
    x, y = ((p[:, i] - centre[i]) / 4000 for i in (0, 1))
    return np.stack([x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3], 1)


def spline(d, p):
    """the smooth correction on top of the matrix, a thin plate spline"""
    centre, knots, weights, affine = (np.array(d[k], float) for k in ('centre', 'control_points', 'weights', 'affine'))
    knots = (knots - centre) / d['scale']
    out = np.empty_like(p)
    for i in range(0, len(p), 20000):
        u = (p[i:i + 20000] - centre) / d['scale']
        r2 = (u * u).sum(1)[:, None] + (knots * knots).sum(1) - 2 * u @ knots.T
        out[i:i + 20000] = affine[0] + u @ affine[1:] - np.sqrt(np.maximum(r2, 0)) @ weights
    return out


def tifxyz(t, src, out, back):
    import tifffile
    c = [tifffile.imread(src / f'{a}.tif') for a in 'xyz']
    ok = np.logical_and.reduce([np.isfinite(a) & (a > 0) for a in c])     # a hole is -1
    q = np.full((*ok.shape, 3), -1, np.float32)
    q[ok] = t(np.stack([a[ok] for a in c], -1), back)
    out.mkdir(parents=True)
    for i, a in enumerate('xyz'):
        tifffile.imwrite(out / f'{a}.tif', q[..., i])
    meta = json.loads((src / 'meta.json').read_text())
    meta['bbox'] = [q[ok].min(0).tolist(), q[ok].max(0).tolist()]
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    for f in src.iterdir():                                               # masks and labels keep their nodes
        if f.is_file() and f.name not in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
            shutil.copy(f, out / f.name)
    return int(ok.sum())


def obj(t, src, out, back):
    lines = src.read_text().splitlines(keepends=True)
    v = [i for i, s in enumerate(lines) if s.startswith('v ')]
    n = [i for i, s in enumerate(lines) if s.startswith('vn ')]
    p = np.array([lines[i].split()[1:4] for i in v], float)
    for i, q in zip(v, t(p, back)):
        lines[i] = ' '.join(['v', *(f'{x:.4f}' for x in q), *lines[i].split()[4:]]) + '\n'
    if n:
        m = t.new_to_old if back else np.linalg.inv(t.new_to_old)
        q = np.array([lines[i].split()[1:4] for i in n], float) @ np.linalg.inv(m[:3, :3])
        for i, x in zip(n, q / np.linalg.norm(q, axis=1, keepdims=True)):
            lines[i] = 'vn ' + ' '.join(f'{a:.6f}' for a in x) + '\n'
    out.write_text(''.join(lines))
    return len(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('transform')
    ap.add_argument('segment', nargs='?', type=Path)
    ap.add_argument('out', nargs='?', type=Path)
    ap.add_argument('--back', action='store_true')
    ap.add_argument('--point', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    a = ap.parse_args()
    t = Transform(a.transform)
    if a.point:
        print(*t([a.point], a.back)[0].round(2))
        return
    if not (a.segment and a.out):
        ap.error('give a segment and an output, or --point')
    if not a.segment.exists():
        ap.error(f'{a.segment} is not there')
    jobs = [(a.segment, a.out)]
    if a.segment.is_dir() and not (a.segment / 'x.tif').exists():
        jobs = [(d, a.out / d.name) for d in sorted(a.segment.iterdir()) if (d / 'x.tif').exists() or d.suffix == '.obj']
        a.out.mkdir(parents=True, exist_ok=True)
    if not jobs:
        ap.error(f'no segments in {a.segment}')
    for src, out in jobs:
        if out.exists():
            ap.error(f'{out} is already there')
        n = (tifxyz if src.is_dir() else obj)(t, src, out, a.back)
        print(n, 'points moved to', out)


if __name__ == '__main__':
    main()
