"""fresh.py FOLDER:SCROLL ...: all sets on places of the fit that were measured after the files in FOLDER had been made (the round add1 of more.py, chosen where our own fit missed most).
Nothing was chosen on them, so this is the cleanest comparison. Writes out/fresh.json. Run it before a scroll is fitted again."""
import json
import sys

import numpy as np

from fitdata import both
from sets import NAMES, load
from work import WORK as H, file_of, now

f = H / 'out/fresh.json'
out = json.loads(f.read_text()) if f.exists() else {}
for a in sys.argv[1:]:
    folder, s = a.split(':')
    (p, n, block, phase), old = both(s, ('add1',)), both(s, ('fit',))[0]
    file = file_of(folder, s)
    places = json.loads(file.read_text())['fit']['fine']['point']['left_out']['places']
    assert places == len(old), 'this file was not fitted on the first places alone'
    T, t = load(s), now().Transform(file)
    T['new'], T['new --sheet'] = t, lambda p, t=t, n=n: t(p, False, n)
    near = min(np.abs(old - q).max(1).min() for q in p)
    out[s] = dict(places=len(p), file=folder, nearest=float(near), **{w: {b: np.linalg.norm(T[b](p) - q, axis=1).round(4).tolist() for b in (*NAMES, 'new', 'new --sheet')} for w, q in (('block', block), ('phase', phase))})
f.write_text(json.dumps(out))
for s, v in out.items():
    print(s, v['places'], 'places, file', v['file'], 'nearest place of its fit', v['nearest'], *(f"\n   {w}: " + ', '.join(f'{b} {np.median(e):.3f}/{np.percentile(e, 90):.3f}' for b, e in v[w].items()) for w in ('block', 'phase')))
