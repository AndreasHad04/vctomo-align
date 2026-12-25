"""reads boxes of a volume from the files of fetchpack.py. A chunk that was never fetched is an error, never background."""
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np


class Pack:
    def __init__(self, file, keep=64):
        z = np.load(f'{file}.npz')
        self.meta = json.loads(str(z['meta']))
        self.at = {tuple(r[:3]): (r[3], r[4]) for r in z['rows'].tolist()}
        self.shape, self.v3 = np.array(self.meta['shape']), 'codecs' in self.meta
        self.n = np.array(self.meta['codecs'][0]['configuration']['chunk_shape'] if self.v3 else self.meta['chunks'])
        self.f, self.mem, self.keep = open(f'{file}.bin', 'rb'), OrderedDict(), keep

    def chunk(self, c):
        if c in self.mem:
            self.mem.move_to_end(c)
            return self.mem[c]
        o, k = self.at[c]
        if k < 0:
            raise ValueError('damaged chunk')
        if k == 0:
            a = np.zeros(self.n, np.uint8)
        else:
            self.f.seek(o)
            b = self.f.read(k)
            if self.v3:
                import vc_delta3d
                b = vc_delta3d.decompress(b, int(np.prod(self.n)))
            elif self.meta['compressor']:
                import numcodecs
                b = numcodecs.get_codec(self.meta['compressor']).decode(b)
            a = np.frombuffer(b, np.uint8).reshape(self.n)
        self.mem[c] = a
        if len(self.mem) > self.keep:
            self.mem.popitem(last=False)
        return a

    def box(self, lo, size):
        """z y x, uint8, zero outside the volume"""
        lo, size = np.asarray(lo, int), np.broadcast_to(size, 3)
        out = np.zeros(size, np.uint8)
        for c in chunks(lo, size, self.n, self.shape):
            a, o = self.chunk(tuple(c)), np.array(c) * self.n
            s, e = np.maximum(lo, o), np.minimum(lo + size, o + self.n)
            out[tuple(slice(i - j, k - j) for i, k, j in zip(s, e, lo))] = a[tuple(slice(i - j, k - j) for i, k, j in zip(s, e, o))]
        return out

    def whole(self):
        return self.box((0, 0, 0), self.shape)


def chunks(lo, size, n, shape):
    """the chunks a box touches"""
    lo, hi = np.maximum(lo, 0), np.minimum(np.asarray(lo) + size, shape)
    if (hi <= lo).any():
        return []
    r = [range(a // k, (b - 1) // k + 1) for a, b, k in zip(lo.tolist(), hi.tolist(), np.asarray(n).tolist())]
    return [(z, y, x) for z in r[0] for y in r[1] for x in r[2]]


def layout(volumes, scroll, which):
    v = next(d for d in volumes if d['scroll'] == scroll and d['which'] == which)
    return np.array(v['chunk']), np.array(v['shape']), f"{scroll}/volumes/{v['name']}"


def there(*files):
    """stops at once when a file of fetchpack.py is missing"""
    for f in files:
        if not (Path(f'{f}.npz').exists() and Path(f'{f}.bin').exists()):
            raise SystemExit(f'{f}.npz and .bin are not there, fetchpack.py makes them')
