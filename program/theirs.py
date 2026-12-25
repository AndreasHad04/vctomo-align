"""theirs.py: every set on the matched places that each author published with his own transforms, measured in his own way.
The author fitted his set to these places (ours of 12-24 had left its places out), so each table favours its owner. Writes out/theirs.json"""
import json

import numpy as np

from sets import NAMES, SCROLLS, load
from work import REPO, WORK as H, file_of, now

E, out, stated = {o: {} for o in NAMES}, {}, {}
for s in SCROLLS:
    T = load(s)
    T['new'] = now().Transform(file_of(REPO / 'transforms', s))
    h = np.genfromtxt(H / f'sets/ours/holdout/{s}.csv', delimiter=',', skip_header=1)
    points = {'ours': (h[:, :3], h[:, 3:6]), **{o: tuple(np.array(T[o].t[k], float) for k in ('fixed_landmarks', 'moving_landmarks')) for o in NAMES[1:]}}
    stated[s] = T['carryover'].info['error']['median']                        # on places left out of its fit, by its own account
    for o, (old, there) in points.items():
        E[o][s] = {a: np.linalg.norm(t(old) - there, axis=1) for a, t in T.items()}
for o, L in E.items():
    q = {a: np.concatenate([e[a] for e in L.values()]) for a in (*NAMES, 'new')}
    med = {s: {a: float(np.median(v)) for a, v in e.items()} for s, e in L.items()}
    out[o] = dict(places=len(q['new']), all={a: np.percentile(v, [50, 90]).tolist() for a, v in q.items()}, scrolls=med)
    first = sum(min(m, key=m.get) == 'new' for m in med.values())
    print(f"places of {o}, {len(q['new'])}: " + ', '.join(f'{a} {v[0]:.2f}/{v[1]:.2f}' for a, v in out[o]['all'].items()) + f', new smallest on {first} of {len(med)} scrolls, against the owner on {sum(m["new"] < m[o] for m in med.values())}')
mine = {s: m['new'] for s, m in out['carryover']['scrolls'].items()}
out['carryover']['stated'] = dict(theirs=float(np.median(list(stated.values()))), new=float(np.median(list(mine.values()))), better=sum(mine[s] < stated[s] for s in SCROLLS), scrolls=stated)
print('left out error that carryover states, median of the scrolls', out['carryover']['stated']['theirs'], 'new on the same places', out['carryover']['stated']['new'], 'smaller on', out['carryover']['stated']['better'])
(H / 'out').mkdir(exist_ok=True)
json.dump(out, open(H / 'out/theirs.json', 'w'))
