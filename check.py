"""Checks a transform on fresh random places, straight from the open data bucket.

    pip install numpy zarr vc-delta3d fsspec aiohttp
    python check.py PHerc0125 --places 40

Takes a cube of 41 voxels at random places of the old volume, finds it in the new volume by correlation
and prints how far the transform is off there, in voxels. About 3 MB a place."""
import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zarr

from align import Transform

BUCKET = 'https://vesuvius-challenge-open-data.s3.amazonaws.com'
HERE = Path(__file__).parent
HALF, REACH = 20, 8                                    # half a cube, how far round the expected place to look


def again(job):
    """the bucket drops a connection now and then"""
    for wait in (1, 3, 9, 27):
        try:
            return job()
        except Exception:
            time.sleep(wait)
    return job()


def volume(scroll, name, level=0):
    return again(lambda: zarr.open_array(f'{BUCKET}/{scroll}/volumes/{name}/{level}', mode='r'))


def cut(volume, centre, half):
    """a cube round a voxel, x y z, or None at the rim"""
    lo = np.array(centre[::-1]) - half
    if (lo < 0).any() or (lo + 2 * half + 1 > volume.shape).any():
        return None
    z, y, x = lo
    n = 2 * half + 1
    return np.asarray(again(lambda: volume[z:z + n, y:y + n, x:x + n]), np.float32)


def find(small, large):
    """where the small cube sits in the large one, as an offset from the middle, x y z, and the correlation there"""
    r = (large.shape[0] - small.shape[0]) // 2
    small = (small - small.mean()) / (small.std() + 1e-6)
    f = lambda a: np.fft.rfftn(a, large.shape, axes=(0, 1, 2))
    g = lambda a: np.fft.irfftn(a, large.shape, axes=(0, 1, 2))[:2 * r + 1, :2 * r + 1, :2 * r + 1] / small.size
    box = np.conj(f(np.ones_like(small)))
    mean, square = g(box * f(large)), g(box * f(large ** 2))
    c = g(np.conj(f(small)) * f(large)) / np.sqrt(np.maximum(square - mean ** 2, 1e-3))
    i = np.array(np.unravel_index(c.argmax(), c.shape))
    if i.min() == 0 or i.max() == 2 * r:
        return None
    step = []
    for axis in np.eye(3, dtype=int):                  # a parabola through the peak and its neighbours
        a, b, d = c[tuple(i - axis)], c[tuple(i)], c[tuple(i + axis)]
        step.append(0.5 * (a - d) / (a - 2 * b + d))
    return (i - r + step)[::-1], c[tuple(i)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scroll')
    ap.add_argument('--places', type=int, default=40)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    row = next(r for r in csv.DictReader(open(HERE / 'summary.csv')) if r['scroll'] == a.scroll)
    file = next((HERE / 'transforms' / a.scroll).glob('*/transform.json'))
    fine, plain = Transform(file), Transform(file)
    plain.fine = plain.bend = None
    old, new = (volume(a.scroll, row[k]) for k in ('old_volume', 'new_volume'))
    small = np.asarray(again(lambda: volume(a.scroll, row['old_volume'], 5)[:]))
    inside = np.argwhere(small > 0)[:, ::-1] * 32 + 16
    todo = np.random.default_rng(a.seed).permutation(inside)[:a.places * 2]

    def one(p):
        q = np.rint(fine([p])[0]).astype(int)
        x, y = cut(old, p, HALF), cut(new, q, HALF + REACH)
        if x is None or y is None or (x == 0).mean() > 0.02 or (y == 0).mean() > 0.1:
            return None
        hit = find(x, y)
        if hit is None or hit[1] < 0.6:
            return None
        seen = q + hit[0]
        return [np.linalg.norm(t([p])[0] - seen) for t in (plain, fine)]

    with ThreadPoolExecutor(12) as pool:
        e = np.array([r for r in pool.map(one, todo) if r][:a.places])
    for name, v in zip(('matrix alone', 'all of the file'), e.T):
        print(f'{a.scroll} {name}: {len(v)} places, median {np.median(v):.2f}, 90 percent under {np.percentile(v, 90):.2f}, worst {v.max():.2f} voxels')


if __name__ == '__main__':
    main()
