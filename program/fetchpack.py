"""fetchpack.py JOBS.json OUT [CONNECTIONS]: compressed chunks of public volumes into one file per job. Nothing is decoded here.
JOBS.json: {tag: {"url": "SCROLL/volumes/NAME/LEVEL", "chunks": "file.npy with z y x" or "all"}}. A second run fetches only what is missing.
OUT/tag.bin holds the bytes, OUT/tag.npz where each chunk lies (length 0: empty in the bucket, -1: damaged)."""
import asyncio
import json
import os
import sys
import time

import aiohttp
import numpy as np

BUCKET = 'https://vesuvius-challenge-open-data.s3.amazonaws.com'
EMPTY = 2 ** 64 - 1
why = {}
got, asked, slow, T0 = [0], [0], [0], time.time()


async def get(web, url, span=None):
    """bytes, or None if the object is not there"""
    for t in range(20):
        try:
            asked[0] += 1
            async with web.get(url, headers={'Range': f'bytes={span}'} if span else {}) as r:
                if r.status in (403, 404):
                    return None
                if r.status not in (200, 206):
                    raise OSError(r.status)
                d = await r.read()
                if span and not span.startswith('-') and len(d) != int(span.split('-')[1]) - int(span.split('-')[0]) + 1:
                    raise OSError('short')
                got[0] += len(d)
                return d
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            err = e
            slow[0] += 1
            why[repr(e)[:40]] = why.get(repr(e)[:40], 0) + 1
            await asyncio.sleep(min(0.2 * 2 ** t, 10))
    raise OSError(f'{url} {span}: {err!r}')


class Store:
    def __init__(self, out, tag, url):
        self.file, self.url, self.rows = f'{out}/{tag}', url, {}
        if os.path.exists(self.file + '.npz'):
            z = np.load(self.file + '.npz')
            self.rows = {tuple(r[:3]): (r[3], r[4]) for r in z['rows'].tolist()}
        self.f = open(self.file + '.bin', 'ab')
        self.end = self.f.seek(0, 2)

    def put(self, c, d):
        if d is None:
            self.rows[c] = (0, 0)
            return
        self.f.write(d)
        self.rows[c] = (self.end, len(d))
        self.end += len(d)

    def save(self):
        self.f.flush()
        r = np.array([(*k, *v) for k, v in self.rows.items()], np.int64).reshape(-1, 5)
        np.savez(self.file + '.part.npz', rows=r, meta=json.dumps(self.meta))
        os.replace(self.file + '.part.npz', self.file + '.npz')


async def main():
    jobs, out, n = json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40
    os.makedirs(out, exist_ok=True)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=n), timeout=aiohttp.ClientTimeout(total=60, sock_connect=8, sock_read=12)) as web:

        async def pieces(items, work, width=n):
            q = iter(items)

            async def worker():
                for x in q:
                    await work(x)
            await asyncio.gather(*(worker() for _ in range(width)))

        for tag, j in jobs.items():
            if os.path.exists('STOPFETCH'):
                break
            t0, b0 = time.time(), got[0]
            s, url = Store(out, j.get('tag', tag), j['url']), f"{BUCKET}/{j['url']}"
            m = await get(web, url + '/zarr.json')
            v3 = m is not None
            s.meta = json.loads(m if v3 else await get(web, url + '/.zarray'))
            shape = s.meta['shape']
            chunk = s.meta['codecs'][0]['configuration']['chunk_shape'] if v3 else s.meta['chunks']
            grid = [-(-a // b) for a, b in zip(shape, chunk)]
            want = np.argwhere(np.ones(grid, bool)) if j['chunks'] == 'all' else np.load(j['chunks'])
            want = [c for c in dict.fromkeys(map(tuple, want.tolist())) if c not in s.rows and all(0 <= i < g for i, g in zip(c, grid))]
            if v3:
                assert s.meta['codecs'][0]['name'] == 'sharding_indexed' and s.meta['codecs'][0]['configuration']['index_location'] == 'end'
                per = [a // b for a, b in zip(s.meta['chunk_grid']['configuration']['chunk_shape'], chunk)]
                size, groups, parts = int(np.prod(per)), {}, []
                for c in want:
                    groups.setdefault(tuple(a // b for a, b in zip(c, per)), []).append(c)

                async def index(g):
                    u = url + '/c/' + '/'.join(map(str, g))
                    d = await get(web, u, f'-{16 * size + 4}')
                    if d is None:
                        for c in groups[g]:
                            s.put(c, None)
                        return
                    ix = np.frombuffer(d[-(16 * size + 4):-4], '<u8').reshape(size, 2)
                    L = []
                    for c in groups[g]:
                        o, k = ix[np.ravel_multi_index(tuple(a % b for a, b in zip(c, per)), per)].tolist()
                        if o == EMPTY:
                            s.put(c, None)
                        else:
                            L.append((o, k, c))
                    run = []
                    for x in sorted(L):                                      # neighbours in the file come with one request
                        if run and (x[0] - run[-1][0] - run[-1][1] > 60000 or x[0] + x[1] - run[0][0] > 3000000):
                            parts.append((u, run))
                            run = []
                        run.append(x)
                    if run:
                        parts.append((u, run))

                async def part(x):
                    u, run = x
                    a = run[0][0]
                    d = await get(web, u, f'{a}-{run[-1][0] + run[-1][1] - 1}')
                    for o, k, c in run:
                        s.put(c, d[o - a:o - a + k])
                await pieces(list(groups), index)
            else:
                sep, parts = s.meta.get('dimension_separator', '.'), want

                async def part(c):
                    d = await get(web, url + '/' + sep.join(map(str, c)))
                    if d is not None and s.meta['compressor'] is None and len(d) != int(np.prod(chunk)):
                        s.rows[c] = (0, -1)
                        return
                    s.put(c, d)
            last = [time.time()]

            async def job(x):
                if os.path.exists('STOPFETCH'):
                    return
                await part(x)
                if time.time() - last[0] > 30:
                    last[0] = time.time()
                    s.save()
                    print(time.strftime('%T'), tag, len(s.rows), f'{got[0] / 1e9:.2f} GB, {(got[0] - b0) / 1e6 / (time.time() - t0):.0f} MB/s, repeated {why}', flush=True)
            await pieces(parts, job)
            s.save()
            s.f.close()
            print(time.strftime('%T'), tag, f'{len(want)} new chunks, {len(s.rows)} in all, {sum(v[1] < 0 for v in s.rows.values())} damaged, {(got[0] - b0) / 1e6:.0f} MB in {time.time() - t0:.0f} s', flush=True)
    print(time.strftime('%T'), 'FETCH_DONE', f'{got[0] / 1e9:.2f} GB, {asked[0]} requests, {slow[0]} repeated {why}, {time.time() - T0:.0f} s', flush=True)


asyncio.run(main())
