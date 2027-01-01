"""Moves a segment between an old volume and the new reconstruction of the same scroll.

    python align.py transform.json my_segment out            old volume to new volume
    python align.py transform.json my_segment out --back     new volume to old volume
    python align.py transform.json my_segment out --sheet    to where the sheet itself lies, see below
    python align.py transform.json --point 4000 3500 9000    one point, x y z

my_segment is a tifxyz folder (x.tif, y.tif, z.tif, meta.json), an .obj file, or a folder with many of them,
in full resolution voxels.
transform.json is in the format of villa/foundation/volume-registration (schema 1.3.0, matrix and bend).

In the old volumes every direction of the papyrus texture is displaced by itself, in the 8.64 um scans by some 2.5 voxels against each other.
A place therefore goes to the mean of all directions.
--sheet uses the normals of the segment and counts the directions as a sheet shows them. The two modes differ by 0.03 to 0.16 voxels in the median, by scroll."""
import argparse
import base64
import json
import shutil
import zlib
from pathlib import Path

import numpy as np


class Transform:
    def __init__(self, file):
        t = json.loads(Path(file).read_text())
        self.new_to_old = np.vstack([t['transformation_matrix'], [0, 0, 0, 1]])
        self.bend = t.get('deformation')
        self.fine = t.get('fit', {}).get('fine')
        if self.fine and self.fine.get('version') != 2:
            raise SystemExit(f'{file} was made for an older align.py')
        new, to, old = Path(file).resolve().parent.name.partition('-to-')      # the folder is named after the two volumes
        self.new, self.old = new if to else None, t.get('fixed_volume', old)

    def __call__(self, p, back=False, normal=None):
        """moves points (n, 3), x y z: old to new, with back new to old. normal: direction across the sheet at every point, for --sheet (nan where it is not known)"""
        p = np.asarray(p, float)
        if self.fine:
            n = np.full(p.shape, np.nan) if normal is None else np.asarray(normal, float)
            q, known = np.empty(p.shape), np.isfinite(n).all(1)
            for part, k in (('sheet', np.flatnonzero(known)), ('point', np.flatnonzero(~known))):
                for i in np.array_split(k, len(k) // 50000 + 1):
                    q[i] = (self.to_old if back else self.to_new)(p[i], part, n[i])
            return q
        m = self.new_to_old if back else np.linalg.inv(self.new_to_old)
        q = p @ m[:3, :3].T + m[:3, 3]
        if self.bend:
            q += spline(self.bend if back else self.bend['inverse'], p)
        return q

    def to_new(self, p, part, normal):
        e, g = self.fine, self.fine[part]
        p = p.copy()
        z = p[:, 2].copy()
        for first in e['missing_slices']:
            p[:, 2] += np.clip(z - first + 1, 0, 1)
        d, z = p[:, :2] - e['centre'], p[:, 2]
        x, y = d.T / 4000
        q = p + np.stack([np.ones(len(p)), x, y, x * x, x * y, y * y, z / 1e4 - 1], 1) @ g['smooth']
        q += np.stack([np.interp(z, e['z'], a) for a in np.transpose(g['drift'])], 1)
        q += views(e, g, d, z, normal if part == 'sheet' else None) + grid(g['rest'], p)
        return q + jump(e, g['jump'], d, z) if 'jump' in g else q

    def to_old(self, q, part, normal):
        m = self.new_to_old[:3]
        p = q @ m[:, :3].T + m[:, 3]
        for _ in range(4):
            p -= (self.to_new(p, part, normal) - q) @ m[:, :3].T
        return p


def views(e, g, d, z, normal):
    """What the old scan got wrong belongs to its views, not to places: the view at the angle f puts what it sees off by `across` along f and by `along` in z.
    Both depend on the place a across the beam, on the height u at the detector in turns, and a little on the way t along the ray.
    A place is seen by the views all round, on one side of the axis, so its shift is their mean, and a sheet is seen best by the views along it."""
    s, n, weight = np.array(e['s']), e['views'], facing(e['facing'], normal)
    h, left, right = z / e['height'] - 0.5, np.zeros((3, 3, len(d))), np.zeros((3, len(d)))
    joint, floors = np.array(e['joint']), np.array(e['floors'])                # the scans that were joined moved against each other
    k0, w = cell(floors, z)
    for f in np.arange(n) * 2 * np.pi / n:
        c, b = np.cos(f), np.sin(f)
        a, t, u = d @ [c, b], d @ [-b, c] / 3000, (z / e['pitch'] - e['sense'] * f / (2 * np.pi)) % 1
        (i, x), (i0, x0), off = cell(s, a), cell(joint, a), []
        for part in ('across', 'along'):
            v = {k: np.array(w) for k, w in g[part].items()}
            m = v['turn'].shape[1]
            j = np.floor(u * m).astype(int)
            y, j, k = u * m - j, j % m, (j + 1) % m
            r = (1 - x) * ((1 - y) * v['turn'][i, j] + y * v['turn'][i, k]) + x * ((1 - y) * v['turn'][i + 1, j] + y * v['turn'][i + 1, k])
            r += np.interp(a, s, v['still'][:, :4] @ [c, b, np.cos(2 * f), np.sin(2 * f)]) + h * np.interp(a, s, v['still'][:, 4:] @ [1, c, b])
            r += t * (np.interp(a, s, v['deep'] @ [1, 0, c, b]) + h * np.interp(a, s, v['deep'][:, 1]) + (1 - y) * v['late'][j] + y * v['late'][k])
            q = v['moves'] @ [1, c, b]
            r += (1 - x0) * ((1 - w) * q[i0, k0] + w * q[i0, k0 + 1]) + x0 * ((1 - w) * q[i0 + 1, k0] + w * q[i0 + 1, k0 + 1])
            off.append(r)
        share, (hh, hz, zz) = np.clip(0.5 - a / (2 * e['overlap']), 0, 1), weight(c, b)
        left += share * np.array(np.broadcast_arrays(hh * c * c, hh * c * b, hz * c, hh * c * b, hh * b * b, hz * b, hz * c, hz * b, zz * np.ones(len(d)))).reshape(3, 3, -1)
        along_f = hh * off[0] + hz * off[1]
        right += share * np.stack([along_f * c, along_f * b, hz * off[0] + zz * off[1]])
    return np.linalg.solve(left.transpose(2, 0, 1), right.T[..., None])[..., 0]


def cell(knots, x):
    """between which knots x lies, and how far on"""
    i = np.clip(np.searchsorted(knots, x, 'right') - 1, 0, len(knots) - 2)
    return i, np.clip((x - knots[i]) / (knots[i + 1] - knots[i]), 0, 1)


def facing(table, normal):
    """how much of a sheet with this normal shows in a view, in the picture across the beam, along z, and in both together. All alike without a normal"""
    if normal is None:
        return lambda c, b: (1, 0, 1)
    flat = np.hypot(normal[:, 0], normal[:, 1])
    k = np.clip(np.interp(np.abs(normal[:, 2]), table['slope'], np.arange(len(table['slope']))), 0, len(table['slope']) - 1.001)
    i, r = k.astype(int), np.arange(len(k))
    rows = [np.array(table[w])[i] * (1 - k + i)[:, None] + np.array(table[w])[i + 1] * (k - i)[:, None] for w in ('across', 'mixed', 'along')]

    def weight(c, b):
        q = (normal[:, 0] * c + normal[:, 1] * b) / np.maximum(flat, 1e-6)
        x = np.clip(np.degrees(np.arccos(np.clip(np.abs(q), 0, 1))) / 10 - 0.5, 0, 7.999)
        j = x.astype(int)
        hh, hz, zz = (v[r, j] * (1 - x + j) + v[r, j + 1] * (x - j) for v in rows)
        return hh, hz * np.sign(q) * np.sign(normal[:, 2]), zz
    return weight


def jump(e, v, d, z):
    """once in a turn the old 8.64 um scans change from one round of the scan to the next, up to 3 voxels along z. Where the picture is made of both it takes sides,
    which no mean over views does. A table over radius and turn, in radial, tangential and z parts"""
    f, r, shift = np.arctan2(d[:, 1], d[:, 0]), np.array(v['radius']), np.array(v['shift'])
    a, m = np.hypot(d[:, 0], d[:, 1]), shift.shape[1]
    u = (z / e['pitch'] - e['sense'] * f / (2 * np.pi)) % 1 * m
    (i, x), j = cell(r, a), np.floor(u).astype(int)
    x, y, j, k = x[:, None], (u - j)[:, None], j % m, (j + 1) % m
    s = (1 - x) * ((1 - y) * shift[i, j] + y * shift[i, k]) + x * ((1 - y) * shift[i + 1, j] + y * shift[i + 1, k])
    return np.stack([s[:, 0] * np.cos(f) - s[:, 1] * np.sin(f), s[:, 0] * np.sin(f) + s[:, 1] * np.cos(f), s[:, 2]], 1)


def grid(r, p):
    """a small smooth rest on a grid, straight lines between the nodes"""
    if isinstance(r['shift'], str):
        r['shift'] = np.frombuffer(zlib.decompress(base64.b64decode(r['shift'])), '<i2').reshape(*r['nodes'], 3) * r['unit']
    q = np.clip((p - r['corner']) / r['step'], 0, np.array(r['nodes']) - 1)
    i = np.minimum(q.astype(int), np.array(r['nodes']) - 2)
    t, out = q - i, 0
    for c in np.ndindex(2, 2, 2):
        out = out + np.prod(np.where(c, t, 1 - t), 1)[:, None] * r['shift'][tuple((i + c).T)]
    return out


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


def unit(v):
    with np.errstate(all='ignore'):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def sheet_normals(c):
    """normals of a grid of points (rows, columns, 3), holes are nan"""
    def step(axis):
        a = np.moveaxis(c, axis, 0)
        on, off = np.full(a.shape, np.nan), np.full(a.shape, np.nan)
        on[:-1], off[1:] = a[1:] - a[:-1], a[1:] - a[:-1]
        return np.moveaxis(np.where(np.isfinite(on), np.where(np.isfinite(off), on + off, on), off), 0, axis)
    return unit(np.cross(step(0), step(1)))


def _resolve_source_ct(transform_file, back):
    import csv

    summary = Path(__file__).resolve().parent / 'summary.csv'
    scroll = Path(transform_file).resolve().parent.parent.name
    if not summary.exists():
        return None
    with summary.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['scroll'] == scroll:
                vol = row['new_volume'] if back else row['old_volume']
                return f'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{scroll}/volumes/{vol}'
    return None


def tifxyz(t, src, out, back, sheet, mask_empty_ct=None, verify_local_ct=False, source_ct=None, max_verify_sites=32):
    import tifffile
    meta, there = json.loads((src / 'meta.json').read_text()), t.old if back else t.new
    if there and there[:14] in str(meta.get('target_volume')):
        raise SystemExit(f'{src} is on {there[:14]} already, that is the target_volume in its meta.json')
    c = [tifffile.imread(src / f'{a}.tif') for a in 'xyz']
    ok = np.logical_and.reduce([np.isfinite(a) & (a > 0) for a in c])     # a hole is -1
    c = np.where(ok[..., None], np.stack(c, -1), np.nan).astype(float)
    q = np.full(c.shape, -1, np.float32)
    q[ok] = t(c[ok], back, sheet_normals(c)[ok] if sheet else None)
    lost, report = None, None
    ok_out = ok
    if mask_empty_ct is not None:
        from occupancy import check_and_mask_empty_ct, mask_extra_file, open_volume, verify_local_ct_shifts

        target_vol = open_volume(mask_empty_ct)
        q_nan = np.where(ok[..., None], q.astype(np.float64), np.nan)
        _, lost, occ_report = check_and_mask_empty_ct(q_nan, target_vol)
        q[lost] = -1.0
        ok_out = ok & ~lost
        report = {'occupancy': occ_report}
        if verify_local_ct:
            if source_ct is None:
                raise SystemExit('--verify-local-ct needs --source-ct when source volume cannot be resolved from summary.csv')
            q_check = np.where(ok_out[..., None], q.astype(np.float64), np.nan)
            report['local_ct_check'] = verify_local_ct_shifts(
                c, q_check, source_ct, target_vol, max_sites=max_verify_sites
            )
    out.mkdir(parents=True)
    for i, a in enumerate('xyz'):
        tifffile.imwrite(out / f'{a}.tif', q[..., i])
    if ok_out.any():
        meta['bbox'] = [q[ok_out].min(0).tolist(), q[ok_out].max(0).tolist()]
    else:
        meta.pop('bbox', None)
    meta.pop('target_volume', None)                                       # the grow tools of vc3d write it, and it would still name the old place
    if there:
        meta['target_volume'] = there
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    warnings = []
    for f in src.iterdir():                                               # masks and labels keep their nodes
        if f.is_file() and f.name not in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
            if lost is not None and f.name in ('mask.png', 'mask.tif'):
                if not mask_extra_file(f, out / f.name, lost):
                    warnings.append(f'{f.name} shape did not match grid {lost.shape}; left unchanged')
            else:
                shutil.copy(f, out / f.name)
    if report is not None:
        if warnings:
            report['occupancy']['warnings'] = warnings
        (out / 'ct_occupancy_report.json').write_text(json.dumps(report, indent=2))
        occ = report['occupancy']
        msg = f"CT occupancy guard: {occ['cells_masked_empty']}/{occ['cells_valid_before']} cells masked ({occ['sites_occupied']}/{occ['sites_checked']} sites occupied)"
        if 'local_ct_check' in report:
            chk = report['local_ct_check']
            msg += f"; local 72^3 check: {chk['sites_matched']}/{chk['sites_occupied']} matched, median residual {chk['median_residual_vox']} vox"
        print(msg)
    return int(ok_out.sum())


def obj(t, src, out, back, sheet):
    lines = src.read_text().splitlines(keepends=True)
    v = [i for i, s in enumerate(lines) if s.startswith('v ')]
    n = [i for i, s in enumerate(lines) if s.startswith('vn ')]
    p = np.array([lines[i].split()[1:4] for i in v], float)
    side = None
    if sheet:
        f = np.array([[int(a.split('/')[0]) for a in s.split()[1:4]] for s in lines if s.startswith('f ')], int).reshape(-1, 3)
        f, side = np.where(f > 0, f - 1, f + len(p)), np.zeros(p.shape)
        for a in f.T:
            np.add.at(side, a, np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]))
        side = unit(side)
    for i, q in zip(v, t(p, back, side)):
        lines[i] = ' '.join(['v', *(f'{x:.4f}' for x in q), *lines[i].split()[4:]]) + '\n'
    if n:
        m = t.new_to_old if back else np.linalg.inv(t.new_to_old)
        q = np.array([lines[i].split()[1:4] for i in n], float) @ np.linalg.inv(m[:3, :3])
        for i, x in zip(n, unit(q)):
            lines[i] = 'vn ' + ' '.join(f'{a:.6f}' for a in x) + '\n'
    out.write_text(''.join(lines))
    return len(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('transform')
    ap.add_argument('segment', nargs='?', type=Path)
    ap.add_argument('out', nargs='?', type=Path)
    ap.add_argument('--back', action='store_true')
    ap.add_argument('--sheet', action='store_true')
    ap.add_argument('--point', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    ap.add_argument('--mask-empty-ct', metavar='ZARR_URL_OR_PATH', help='mask tifxyz cells absent in the target CT volume beyond 200 vox')
    ap.add_argument('--verify-local-ct', action='store_true', help='cross-check moved sites with local 72^3 least-squares CT block shifts (requires --mask-empty-ct)')
    ap.add_argument('--source-ct', metavar='ZARR_URL_OR_PATH', help='source CT volume for --verify-local-ct (defaults to the paired open-data volume in summary.csv)')
    a = ap.parse_args()
    if a.verify_local_ct and not a.mask_empty_ct:
        ap.error('--verify-local-ct requires --mask-empty-ct ZARR_URL_OR_PATH')
    if a.source_ct and not a.verify_local_ct:
        ap.error('--source-ct is only used with --verify-local-ct')
    t = Transform(a.transform)
    source_ct = a.source_ct or (_resolve_source_ct(a.transform, a.back) if a.verify_local_ct else None)
    if a.point:
        q = t([a.point], a.back)
        print(*q[0].round(2))
        if a.mask_empty_ct:
            from occupancy import check_and_mask_empty_ct

            _, lost, occ = check_and_mask_empty_ct(q, a.mask_empty_ct)
            print(f"ct_occupied={not bool(lost[0])} ({occ['sites_occupied']}/{occ['sites_checked']} sites occupied)")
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
        if src.is_dir():
            n = tifxyz(t, src, out, a.back, a.sheet, a.mask_empty_ct, a.verify_local_ct, source_ct)
        else:
            n = obj(t, src, out, a.back, a.sheet)
            if a.mask_empty_ct:
                print('note: --mask-empty-ct only masks tifxyz folders; .obj vertices were left unmasked')
        print(n, 'points moved to', out)


if __name__ == '__main__':
    main()
