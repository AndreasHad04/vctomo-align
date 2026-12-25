"""what the views do not explain: a smooth field on a coarse grid, straight lines between the nodes.
The nodes are found by least squares with a price on every difference between neighbours and a small one on the value itself."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


class Rest:
    def __init__(self, lo, hi, h=250, stiff=1.0, small=0.02, up=1.0):
        """h: distance of the nodes, one number or x y z. up: how much stiffer the field is along z"""
        self.lo, self.h = np.asarray(lo, float), h
        self.n = np.ceil((np.asarray(hi) - self.lo) / h).astype(int) + 1
        self.stiff, self.small = stiff, small
        n, N = self.n, int(np.prod(self.n))
        i = np.arange(N).reshape(n)
        L = []
        for ax in range(3):
            a, b = np.take(i, range(n[ax] - 1), ax).ravel(), np.take(i, range(1, n[ax]), ax).ravel()
            r = np.arange(len(a))
            L.append(np.sqrt(up if ax == 2 else 1.0) * sp.csr_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[r, r], np.r_[a, b])), (len(a), N)))
        D = sp.vstack(L)
        self.K = (stiff * D.T @ D + small * sp.eye(N)).tocsc()

    def weights(self, p):
        q = (p - self.lo) / self.h
        i = np.clip(np.floor(q).astype(int), 0, self.n - 2)
        t = np.clip(q - i, 0, 1)
        r = np.arange(len(p))
        R, J, V = [], [], []
        for c in np.ndindex(2, 2, 2):
            c = np.array(c)
            R.append(r)
            J.append(np.ravel_multi_index(tuple((i + c).T), tuple(self.n)))
            V.append(np.prod(np.where(c, t, 1 - t), 1))
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(J))), (len(p), int(np.prod(self.n))))

    def fit(self, p, e, rounds=4):
        A, w = self.weights(p), 1 / (1 + (np.linalg.norm(e, axis=1) / 1.0) ** 2)
        for _ in range(rounds):
            W = A.multiply(w[:, None]).tocsr()
            s = splu((A.T @ W + self.K).tocsc(), permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True))
            self.v = s.solve(W.T @ e)
            r = np.linalg.norm(A @ self.v - e, axis=1)
            w = 1 / (1 + (r / max(3 * np.median(r), 0.05)) ** 2)
        return self

    def __call__(self, p):
        return self.weights(p) @ self.v
