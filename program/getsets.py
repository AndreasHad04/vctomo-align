"""getsets.py: fetches our files of December 24, 2026, from the history of this repository, 39 small files.
getsets.py all: also the transform files of scroll-relink, scan-bridge and carryover, 76 more. The search of the test (measure.py) starts from the places of all four sets. Data only."""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from work import REPO, WORK

SOURCE = {
    'scroll-relink': 'milosontheGIT/scroll-relink/8f84ca91150cd7cf9eed69a6edddf4a14f742add',
    'scan-bridge': 'Tyleresch/scan-bridge/905cedad15d5da4b8fe1e33d23d266efceb9abbb',
    'carryover': 'vidigoat/carryover/c1d59eb9ba90882a407e66e3d9d00d6449dc9a8c',
    'ours': 'AndreasHad04/vctomo-align/e771829b7355ae2d95c23f268a18f14f9f710162',
}


def fetch(job):
    name, there, here = job
    f = WORK / 'sets' / name / here
    if f.exists():
        return
    for wait in (1, 3, 9, 27, 0):
        try:
            b = urllib.request.urlopen(f'https://raw.githubusercontent.com/{SOURCE[name]}/{there}', timeout=60).read()
            break
        except Exception:
            if not wait:
                raise
            time.sleep(wait)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix('.part').write_bytes(b)
    f.with_suffix('.part').rename(f)


def main():
    jobs = [('ours', 'align.py', 'align.py')]
    for d in sorted((REPO / 'transforms').glob('*/*')):
        s, pair = d.parent.name, d.name
        jobs += [('ours', f'transforms/{s}/{pair}/transform.json', f'{s}/{pair}/transform.json'), ('ours', f'holdout/{s}.csv', f'holdout/{s}.csv')]
        if 'all' not in sys.argv:
            continue
        jobs += [('scroll-relink', f'transforms/{s}-{pair}/transform.json', f'{s}-{pair}/transform.json'), ('scan-bridge', f'transforms/{s}/{pair}/transform.json', f'{s}/{pair}/transform.json')]
        jobs += [('carryover', f'carryover/links/{s}_{pair}{e}', f'{s}_{pair}{e}') for e in ('.json', '.info.json')]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, jobs))
    print(len(jobs), 'files in', WORK / 'sets')


if __name__ == '__main__':
    main()
