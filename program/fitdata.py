"""the measured places of the fit, and the part of the map that depends on the place itself"""
import numpy as np
import scipy.linalg as sl

import fitlib as F
from work import WORK as H


def both(s, names=('fit', 'add1')):
    """places of the fit with both measures"""
    L = []
    for name in names:
        a, b = H / f'out/{name}_{s}.npz', H / f'out/phase_{name}_{s}.npz'
        if a.exists() and b.exists():
            z, x = np.load(a), np.load(b)
            if len(z['p']) != len(x['found']):
                continue
            k = (z['corr'][:, 0] > .5) & (z['top'][:, 0] - z['second'][:, 0] > .1) & np.isfinite(z['halves']).all((1, 2)) & np.isfinite(x['found']).all(1)
            L.append((z['p'][k], z['sheet'][k], z['found'][k, 0], x['found'][k]))
    return [np.concatenate(v) for v in zip(*L)]


class Place:
    """table over radius and turn of the place itself: near the jump of the 8.64 um scans the picture takes sides, which no mean over views does"""

    def __init__(self, S, p, nr=7, nu=48, lam=1e-5):
        a, r = self.at(S, p)
        self.S, self.rk, self.uk = S, np.round(np.linspace(0, r.max(), nr), 1), np.arange(nu) / nu
        Dr, Du = F.bend(self.rk / 4000), F.bend(self.uk, 1.0)
        self.K = np.kron(1e-4 * Dr.T @ Dr, np.eye(nu) / nu) + np.kron(np.eye(nr) / nr, lam * Du.T @ Du) + 1e-3 * np.eye(nr * nu) / nu

    @staticmethod
    def at(S, p):
        d = p[:, :2] - S.c
        return np.arctan2(d[:, 1], d[:, 0]), np.hypot(*d.T)

    def rows(self, p):
        a, r = self.at(self.S, p)
        return F.cross(F.hats(r, self.rk), F.hats(p[:, 2] / self.S.pitch - self.S.sign * a / 2 / np.pi, self.uk, 1.0)), np.cos(a), np.sin(a)

    def fit(self, p, e, rounds=4):
        T, c, s = self.rows(p)
        y, w = np.stack([e[:, 0] * c + e[:, 1] * s, -e[:, 0] * s + e[:, 1] * c, e[:, 2]], 1), np.ones(len(e))
        for _ in range(rounds):
            A = T.multiply(w[:, None]).tocsr()
            self.v = sl.solve((T.T @ A).toarray() + self.K * len(e) / 1000, A.T @ y, assume_a='pos')
            q = np.linalg.norm(T @ self.v - y, axis=1)
            w = 1 / (1 + (q / max(2 * np.median(q), .02)) ** 2)
        return self

    def __call__(self, p):
        T, c, s = self.rows(p)
        g = T @ self.v
        return np.stack([g[:, 0] * c - g[:, 1] * s, g[:, 0] * s + g[:, 1] * c, g[:, 2]], 1)
