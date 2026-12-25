"""Checks a transform on fresh random places, straight from the open data bucket.

    pip install numpy scipy zarr vc-delta3d fsspec aiohttp
    python check.py PHerc0125 --places 40

Takes a block of 64 voxels at random places of the old volume, finds it in the new volume with the search of the test (program/match.py)
and prints how far the transform is off there, in voxels. About 3 MB a place."""
import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zarr

from align import Transform

BUCKET = 'https://vesuvius-challenge-open-data.s3.amazonaws.com'
HERE = Path(__file__).resolve().parent
HALF, REACH = 32, 8                                    # half a block, how far round the expected place to look
sys.path.append(str(HERE / 'program'))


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


def cut(volume, lo, size):
    """a box z y x, or None at the rim"""
    lo, hi = np.asarray(lo, int), np.asarray(lo, int) + size
    if (lo < 0).any() or (hi > volume.shape).any():
        return None
    return np.asarray(again(lambda: volume[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]))


def main():
    import match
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
    todo = np.unique(np.argwhere(small > 0) // 2, axis=0) * 2 * HALF               # one block is one chunk of the old volume
    todo = np.random.default_rng(a.seed).permutation(todo)[:a.places * 4]
    long = np.diag(np.linalg.inv(fine.new_to_old))[:3][::-1]                       # how many new voxels one old voxel is long, z y x

    def one(lo):
        p = (lo + HALF - 0.5)[::-1]
        q = fine([p])
        x = cut(old, lo, 2 * HALF)
        if x is None or (x == 0).mean() > 0.1:
            return None
        start, size = match.region(q[:, ::-1], long, HALF, REACH)
        y = cut(new, start, size)
        if y is None or (y == 0).mean() > 0.4:
            return None
        hit = match.measure(x, *match.smooth(y), start, p, lo, q, long, REACH, None)
        if not hit or not hit[0] or hit[0]['corr'] < 0.5 or hit[0]['top'] - hit[0]['second'] < 0.1:
            return None                                                            # no papyrus, or more than one place it could be
        return [np.linalg.norm(t([p])[0] - hit[0]['found']) for t in (plain, fine)]

    with ThreadPoolExecutor(8) as pool:
        e = np.array([r for r in pool.map(one, todo) if r][:a.places])
    for name, v in zip(('matrix alone', 'all of the file'), e.T):
        print(f'{a.scroll} {name}: {len(v)} places, median {np.median(v):.2f}, 90 percent under {np.percentile(v, 90):.2f}, worst {v.max():.2f} voxels')


if __name__ == '__main__':
    main()
