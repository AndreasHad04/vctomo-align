"""fetchmesh.py: the published segments on the old volumes, as they are, about 100 MB"""
import csv
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from work import HERE, REPO, WORK

B, OUT = 'https://vesuvius-challenge-open-data.s3.amazonaws.com', WORK / 'mesh'
old = {d['scroll']: d['name'][:14] for d in json.load(open(HERE / 'volumes.json')) if d['which'] == 'old'}


def get(u):
    for w in (1, 3, 9, 20, 40, 0):
        try:
            return urllib.request.urlopen(u, timeout=60).read()
        except Exception:
            if not w:
                raise
            time.sleep(w)


def one(row):
    s, g = row['scroll'], row['segment']
    page = get(f'{B}/?list-type=2&prefix={s}/segments/{g}&delimiter=/').decode()
    many = []
    for folder in re.findall(r'<CommonPrefixes><Prefix>([^<]*)</Prefix>', page):
        k = re.findall(r'<CommonPrefixes><Prefix>([^<]*)</Prefix>', get(f'{B}/?list-type=2&prefix={folder}mesh/&delimiter=/').decode())
        many += [x for x in k if f'-on-{old[s]}-' in x and x.endswith('.tifxyz/')]
    if not many:
        return s, g, 0
    d = OUT / s / many[0].split('/')[-2]
    d.mkdir(parents=True, exist_ok=True)
    for f in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
        if not (d / f).exists():
            b = get(f'{B}/{many[0]}{f}')
            (d / (f + '.part')).write_bytes(b)
            (d / (f + '.part')).rename(d / f)
    return s, g, len(many)


with ThreadPoolExecutor(16) as ex:
    r = list(ex.map(one, csv.DictReader(open(REPO / 'segments.csv'))))
print('MESH_DONE', len(r), 'segments, without a mesh', [x for x in r if x[2] == 0], 'with more than one', [x for x in r if x[2] > 1])
