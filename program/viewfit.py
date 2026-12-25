"""The transform as the scan makes it. The old reconstruction left out what the new one corrects: the lens, the true travel of the stage, the time at which every row is read,
the opening of the beam, and that the sample stood a little differently in each of the scans that were joined. All of it acts on views, not on places:
a view (angle f) puts what it sees off by across(s, u) in the direction of f and by along(s, u) in z, where s is the place across the beam, u the height on the detector in turns
and t the way along the ray. A place is put together from the views of all angles, so its shift is their mean, with weights that tell how much papyrus texture faces each view.
Everything is linear in the tables, so they are found by one penalised least squares fit."""
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

import fitlib as F
import model as M


class Setup:
    def __init__(self, s, rmax, height, J=36, nu=24, step=250, fine=70, degree=2, zstep=1000, zspan=None, lam=None, drift=None):
        v = M.V[s, 'old']
        self.s, self.J, self.degree = s, J, degree
        self.c = (np.array(v['shape'][:0:-1]) - 1) / 2
        self.pitch, self.sign = M.helix(s)
        self.height, self.ramp = height, max(M.seams(s)[0], 30.0)
        self.lam = dict(z=1e-3, s=1e-4, u=1e-4, still=1e-4, small=1e-3, drift=1e-4)
        self.lam.update(lam or {})
        r = M.radii(s, rmax, step, fine)
        k = np.r_[-r[r > 0][::-1], np.linspace(0, self.ramp, 3) if self.ramp > 60 else [0, self.ramp]]
        self.sk = k[np.r_[True, np.diff(k) > 15]]
        self.uk = np.arange(nu) / nu
        z0, z1 = zspan
        self.zk = np.linspace(z0, z1, max(int(round((z1 - z0) / zstep)), 2) + 1)
        self.f = np.arange(2 * J) * np.pi / J                               # views all round
        ns, nz = len(self.sk), len(self.zk)
        self.nb = (degree + 1) * (degree + 2) // 2 + 1
        self.blocks = [('turn', ns, nu), ('still', ns, 7), ('depth', ns, 4), ('depth turn', 1, nu)]
        self.dk = None
        if drift:                                                            # the scans that were joined moved against each other, and not evenly
            b, a = M.seams(s)[1], M.seams(s)[-1]
            self.sd = np.r_[-max(rmax, a + 300), np.linspace(-a, -b, 3), 0.0]
            self.dk = np.linspace(z0, z1, max(int(round((z1 - z0) / drift)), 2) + 1)
            self.blocks.append(('drift', len(self.sd), 3 * len(self.dk)))
        self.k = sum(a * b for _, a, b in self.blocks)
        self.m = self.nb + nz

    def penalty(self):
        l, nu = self.lam, len(self.uk)
        Dz, Ds, Du = F.bend(self.zk / 1e4), F.bend(self.sk / 4000), F.bend(self.uk, 1.0)
        w = np.gradient(self.sk) / (self.sk[-1] - self.sk[0])
        n = 3 * self.m + 2 * self.k
        P, i = np.zeros((n, n)), 0

        def put(K):
            nonlocal i
            P[i:i + len(K), i:i + len(K)] = K
            i += len(K)
        for _ in range(3):
            put(1e-7 * np.eye(self.nb))
            put(l['z'] * Dz.T @ Dz + l['small'] * np.eye(len(self.zk)))
        for _ in range(2):
            put(np.kron(l['s'] * Ds.T @ Ds, np.eye(nu) / nu) + np.kron(np.diag(w), l['u'] * Du.T @ Du) + l['small'] * np.kron(np.diag(w), np.eye(nu) / nu))
            for q in (7, 4):
                put(np.kron(l['still'] * Ds.T @ Ds, np.eye(q)) + l['small'] * np.kron(np.diag(w), np.eye(q)))
            put(l['u'] * Du.T @ Du + l['small'] * np.eye(nu) / nu)
            if self.dk is not None:
                D = F.bend(self.dk / 1e4)
                put(np.kron(np.eye(len(self.sd)), np.kron(l['drift'] * D.T @ D + l['small'] * np.eye(len(self.dk)) / len(self.dk), np.eye(3))))
        P[np.diag_indices(n)] += 1e-9
        return P

    def base(self, p):
        x, y = ((p[:, :2] - self.c) / 4000).T
        return np.c_[F.powers(x, y, self.degree), p[:, 2] / 1e4 - 1, F.hats(p[:, 2], self.zk).toarray()]

    def view(self, p, f):
        """columns of one view for every place, and how much the view counts there"""
        d, n = p[:, :2] - self.c, len(p)
        s, t = d @ [np.cos(f), np.sin(f)], d @ [-np.sin(f), np.cos(f)] / 3000
        z, R = p[:, 2] / self.height - 0.5, F.hats(s, self.sk)
        U = F.hats(p[:, 2] / self.pitch - self.sign * f / (2 * np.pi), self.uk, 1.0)
        one = np.ones(n)
        still = np.stack([one * np.cos(f), one * np.sin(f), one * np.cos(2 * f), one * np.sin(2 * f), z, z * np.cos(f), z * np.sin(f)], 1)
        deep = np.stack([t, t * z, t * np.cos(f), t * np.sin(f)], 1)
        L = [F.cross(R, U), F.cross(R, sp.csr_matrix(still)), F.cross(R, sp.csr_matrix(deep)), U.multiply(t[:, None])]
        if self.dk is not None:
            L.append(F.cross(F.hats(s, self.sd), F.cross(F.hats(p[:, 2], self.dk), sp.csr_matrix(np.stack([one, one * np.cos(f), one * np.sin(f)], 1)))))
        T = sp.hstack(L).tocsr()
        return T, np.clip(0.5 - s / (2 * self.ramp), 0, 1)


class Fast:
    """the same fit for the case that all directions count alike: then x and y depend only on `across` and z only on `along`, and the two systems are solved by themselves"""

    def __init__(self, S, p):
        n, J, m, k = len(p), S.J, S.m, S.k
        self.S, self.n = S, n
        A = S.base(p)
        self.X, self.Z = np.zeros((2 * n, 2 * m + k), np.float32), np.zeros((n, m + k), np.float32)
        self.X[:n, :m], self.X[n:, m:2 * m], self.Z[:, :m] = A, A, A
        for f in S.f:
            T, h = S.view(p, f)
            i = np.flatnonzero(h)
            T = T[i].multiply((h[i] / J)[:, None]).toarray().astype(np.float32)
            self.X[i, 2 * m:] += 2 * np.cos(f) * T
            self.X[n + i, 2 * m:] += 2 * np.sin(f) * T
            self.Z[i, m:] += T
        P = S.penalty()
        a, b = np.r_[0:2 * m, 3 * m:3 * m + k], np.r_[2 * m:3 * m, 3 * m + k:3 * m + 2 * k]
        self.a, self.b, self.Px, self.Pz = a, b, P[np.ix_(a, a)], P[np.ix_(b, b)]

    def solve(self, d, use=None, w=None, rounds=6, floor=0.02):
        """c in the order of Setup, the error of every place, the weights. use: places in the fit, w: weights to start from"""
        use = np.ones(self.n, bool) if use is None else use
        w = np.ones(self.n) if w is None else w
        scale = use.sum() / 1000
        c = np.zeros(3 * self.S.m + 2 * self.S.k)
        for _ in range(rounds):
            v = np.where(use, w, 0)
            for A, P, y, q, at in ((self.X, self.Px, np.r_[d[:, 0], d[:, 1]], np.r_[v, v], self.a), (self.Z, self.Pz, d[:, 2], v, self.b)):
                i = np.flatnonzero(q)
                B = (A[i] * np.sqrt(q[i])[:, None]).astype(np.float64)
                N = P * scale + sl.blas.dsyrk(1.0, B, trans=1, lower=1)
                c[at] = sl.cho_solve(sl.cho_factor(N, lower=True, check_finite=False), B.T @ (np.sqrt(q[i]) * y[i]), check_finite=False)
            g = self.X @ c[self.a]
            r = np.stack([g[:self.n], g[self.n:], self.Z @ c[self.b]], 1) - d
            e = np.linalg.norm(r, axis=1)
            w = 1 / (1 + (e / max(2 * np.median(e[use]), floor)) ** 2)
        return c, r, w


def facing(table, n):
    """function of a view angle: the weights (across, mixed, along) with which a place with the sheet normal n sees that view"""
    q = np.hypot(n[:, 0], n[:, 1])
    m = n[:, :2] / np.maximum(q, 1e-6)[:, None]
    k = np.clip(np.interp(np.abs(n[:, 2]), table['slope'], np.arange(len(table['slope']))), 0, len(table['slope']) - 1.001)
    i = k.astype(int)
    a = (k - i)[:, None]
    T = {w: np.array(table[w]) for w in ('across', 'mixed', 'along')}
    T = {w: v[i] * (1 - a) + v[i + 1] * a for w, v in T.items()}
    r = np.arange(len(n))

    def at(f):
        c = m @ [np.cos(f), np.sin(f)]
        x = np.clip(np.degrees(np.arccos(np.clip(np.abs(c), 0, 1))) / 10 - 0.5, 0, 7.999)
        j = x.astype(int)
        hh, hz, zz = (v[r, j] * (1 - x + j) + v[r, j + 1] * (x - j) for v in (T['across'], T['mixed'], T['along']))
        return hh, hz * np.sign(c) * np.sign(n[:, 2]), zz
    return at


class Facing:
    """the fit for places whose sheet normal is known: least squares over all views, weighted by how the sheet faces them, for x, y and z together"""

    def __init__(self, S, p, n, table):
        N, m, k = len(p), S.m, S.k
        self.S, self.n, W = S, N, facing(table, n)
        A, Y = S.base(p), [np.zeros((N, 2 * k), np.float32) for _ in range(3)]
        H = np.zeros((N, 3, 3))
        for f in S.f:
            T, h = S.view(p, f)
            hh, hz, zz = W(f)
            c, s = np.cos(f), np.sin(f)
            i = np.flatnonzero(h)
            T = T[i].toarray().astype(np.float32)
            col = lambda v: (h * v)[i, None].astype(np.float32)
            Y[0][i, :k] += T * col(hh * c)
            Y[0][i, k:] += T * col(hz * c)
            Y[1][i, :k] += T * col(hh * s)
            Y[1][i, k:] += T * col(hz * s)
            Y[2][i, :k] += T * col(hz)
            Y[2][i, k:] += T * col(zz)
            for a, b, v in ((0, 0, hh * c * c), (0, 1, hh * c * s), (1, 1, hh * s * s), (0, 2, hz * c), (1, 2, hz * s), (2, 2, zz)):
                H[:, a, b] += h * v
        H[:, 1, 0], H[:, 2, 0], H[:, 2, 1] = H[:, 0, 1], H[:, 0, 2], H[:, 1, 2]
        I = np.linalg.inv(H).astype(np.float32)
        self.X = np.zeros((3 * N, 3 * m + 2 * k), np.float32)
        for a in range(3):
            self.X[a * N:(a + 1) * N, a * m:(a + 1) * m] = A
            for b in range(3):
                self.X[a * N:(a + 1) * N, 3 * m:] += Y[b] * I[:, a, b][:, None]
        self.P = S.penalty()

    def solve(self, d, use=None, w=None, rounds=6, floor=0.02):
        use = np.ones(self.n, bool) if use is None else use
        w, y = np.ones(self.n) if w is None else w, d.T.ravel()
        for _ in range(rounds):
            q = np.tile(np.where(use, w, 0), 3)
            i = np.flatnonzero(q)
            v = np.sqrt(q[i])
            G, b = self.P * (use.sum() / 1000), np.zeros(len(self.P))
            for j in np.array_split(np.arange(len(i)), max(len(i) // 6000, 1)):
                B = (self.X[i[j]] * v[j, None]).astype(np.float64)
                G = G + sl.blas.dsyrk(1.0, B, trans=1, lower=1)
                b += B.T @ (v[j] * y[i[j]])
            c = sl.cho_solve(sl.cho_factor(G, lower=True, check_finite=False), b, check_finite=False)
            r = (self.X @ c.astype(np.float32) - y).reshape(3, -1).T.astype(np.float64)
            e = np.linalg.norm(r, axis=1)
            w = 1 / (1 + (e / max(2 * np.median(e[use]), floor)) ** 2)
        return c, r, w
