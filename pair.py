"""One training pair from a new volume: the scan along a moved segment and the ink map of the fine scan on the same pixels.

    python pair.py segments/PHerc0814/20260226000000 pair.npz --row 700 --col 100 --size 512 --layers 32

The folder comes from the release file segments_on_the_new_volumes.zip. One pixel is one voxel of the new volume, --row and
--col count from the upper left corner of the mesh. Without them the window with the most papyrus is taken. pair.npz holds ct (layers, size, size), ink (size, size), both 0 to 255,
and xyz, the place of every pixel in the new volume. Only the cubes of the volume that are needed get downloaded."""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagecodecs
import numpy as np
import tifffile

import check


def raster(grid, step, row, col, size):
    """nodes (rows, cols, 3) to one point a voxel, NaN where a node of the cell is missing"""
    g = np.where((grid > 0).all(-1, keepdims=True), grid, np.nan)
    r, c = (row + np.arange(size)) / step, (col + np.arange(size)) / step
    if r[-1] > g.shape[0] - 1 or c[-1] > g.shape[1] - 1:
        raise SystemExit(f'the mesh is {int((g.shape[0] - 1) * step)} by {int((g.shape[1] - 1) * step)} pixels')
    i, j = np.minimum(r.astype(int), g.shape[0] - 2), np.minimum(c.astype(int), g.shape[1] - 2)
    u, v = (r - i)[:, None, None], (c - j)[None, :, None]
    top = g[i][:, j] * (1 - v) + g[i][:, j + 1] * v
    low = g[i + 1][:, j] * (1 - v) + g[i + 1][:, j + 1] * v
    return top * (1 - u) + low * u


def fullest(grid, step, size):
    """the window of size pixels with the most nodes on papyrus"""
    ok = np.pad((grid > 0).all(-1).astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = int(np.ceil((size - 1) / step)) + 1
    if n > grid.shape[0] or n > grid.shape[1]:
        raise SystemExit(f'the mesh is {int((grid.shape[0] - 1) * step)} by {int((grid.shape[1] - 1) * step)} pixels, take a smaller --size')
    s = ok[n:, n:] - ok[:-n, n:] - ok[n:, :-n] + ok[:-n, :-n]
    return tuple(int(v * step) for v in np.unravel_index(s.argmax(), s.shape))


def sample(volume, p):
    """trilinear, p is x y z, 0 outside. Fetches only the cubes that hold a point, many at a time"""
    size, top = np.array(volume.chunks), np.array(volume.shape)
    q = p[..., ::-1]
    ok = np.isfinite(q).all(-1)
    ok[ok] = ((q[ok] >= 0) & (q[ok] < top - 1)).all(-1)
    q = q[ok]
    a = np.floor(q).astype(int)
    f = q - a
    corners = [np.array(k) for k in np.ndindex(2, 2, 2)]
    lo, hi = a.min(0) // size, (a.max(0) + 1) // size + 1
    need = np.zeros(hi - lo, bool)
    for k in corners:
        need[tuple(((a + k) // size - lo).T)] = True
    number = np.cumsum(need).reshape(need.shape) - 1

    def cube(i):
        c = (i + lo) * size
        got = np.asarray(check.again(lambda: volume[c[0]:c[0] + size[0], c[1]:c[1] + size[1], c[2]:c[2] + size[2]]))
        full = np.zeros(size, np.uint8)
        full[tuple(slice(n) for n in got.shape)] = got
        return full

    with ThreadPoolExecutor(32) as pool:
        cubes = np.stack(list(pool.map(cube, np.argwhere(need))))
    s = 0
    for k in corners:
        n, r = np.divmod(a + k, size)
        s = s + np.prod(np.where(k, f, 1 - f), 1) * cubes[(number[tuple((n - lo).T)], *r.T)]
    out = np.zeros(p.shape[:-1], np.uint8)
    out[ok] = np.clip(np.rint(s), 0, 255)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('segment', type=Path)
    ap.add_argument('out')
    ap.add_argument('--row', type=int)
    ap.add_argument('--col', type=int)
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--layers', type=int, default=32)
    a = ap.parse_args()
    meta = json.loads((a.segment / 'meta.json').read_text())
    grid = np.stack([tifffile.imread(a.segment / f'{c}.tif') for c in 'xyz'], -1).astype(np.float64)
    step = 1 / meta['scale'][0]
    if a.row is None or a.col is None:
        a.row, a.col = fullest(grid, step, a.size)
    p = raster(grid, step, a.row, a.col, a.size)
    if not np.isfinite(p).all(-1).any():
        raise SystemExit('no papyrus in this window')
    n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    volume = check.volume(meta['scroll'], meta['volume'])
    depth = np.arange(a.layers) - (a.layers - 1) / 2
    ct = sample(volume, p + depth[:, None, None, None] * n)
    ink = np.zeros((a.size, a.size), np.uint8)
    if meta.get('ink_map'):
        b = check.again(lambda: urllib.request.urlopen(meta['ink_map_small'], timeout=120).read())
        m = imagecodecs.jpeg_decode(b).astype(np.float32)
        m = m.mean(-1) if m.ndim == 3 else m
        kx, ky = m.shape[1] / ((grid.shape[1] - 1) * step), m.shape[0] / ((grid.shape[0] - 1) * step)
        x = ((a.col + np.arange(a.size)) + .5) * kx - .5
        y = ((a.row + np.arange(a.size)) + .5) * ky - .5
        rows = np.stack([np.interp(y, np.arange(m.shape[0]), v) for v in m[:, max(0, int(x[0]) - 1):int(x[-1]) + 3].T], 1)
        ink = np.rint([np.interp(x - max(0, int(x[0]) - 1), np.arange(rows.shape[1]), v) for v in rows]).astype(np.uint8)
    np.savez_compressed(a.out, ct=ct, ink=ink, xyz=p.astype(np.float32))
    print(f'{a.out}: row {a.row}, col {a.col}, ct {ct.shape}, papyrus on {np.isfinite(p).all(-1).mean():.0%} of the pixels, ink map', 'yes' if meta.get('ink_map') else 'none')


if __name__ == '__main__':
    main()
