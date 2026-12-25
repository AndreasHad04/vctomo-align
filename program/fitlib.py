"""small parts of the fit: straight lines between knots, the price of a bend, polynomials, products of tables"""
import numpy as np
import scipy.sparse as sp


def hats(x, k, period=None):
    """linear interpolation on the knots k as a sparse matrix"""
    k = np.asarray(k, float)
    n = len(k)
    if period:
        x = (np.asarray(x) - k[0]) % period + k[0]
        g = np.r_[k, k[0] + period]
    else:
        x, g = np.clip(x, k[0], k[-1]), k
    i = np.clip(np.searchsorted(g, x, 'right') - 1, 0, len(g) - 2)
    t = (x - g[i]) / (g[i + 1] - g[i])
    r = np.arange(len(x))
    return sp.csr_matrix((np.r_[1 - t, t], (np.r_[r, r], np.r_[i, (i + 1) % n])), (len(x), n))


def bend(k, period=None):
    """rows that measure the change of slope at every knot, in units that do not depend on the spacing"""
    k = np.asarray(k, float)
    n, L = len(k), []
    span = period or (k[-1] - k[0])
    for i in range(n) if period else range(1, n - 1):
        a, b = (i - 1) % n, (i + 1) % n
        h, g = (k[i] - k[a]) % span if period else k[i] - k[a], (k[b] - k[i]) % span if period else k[b] - k[i]
        w = np.sqrt((h + g) / 2 / span) * span ** 2
        r = np.zeros(n)
        r[a], r[i], r[b] = w * 2 / (h * (h + g)), -w * 2 / (h * g), w * 2 / (g * (h + g))
        L.append(r)
    return np.array(L).reshape(-1, n)


def powers(x, y, degree):
    return np.stack([x ** i * y ** (t - i) for t in range(degree + 1) for i in range(t, -1, -1)], 1)


def cross(A, B):
    """row by row product of two sparse matrices"""
    A, B = A.tocoo(), B.tocsr()
    k = np.diff(B.indptr)
    m = k[A.row]
    start = np.repeat(B.indptr[A.row], m) + (np.arange(m.sum()) - np.repeat(np.r_[0, m.cumsum()[:-1]], m))
    r = np.repeat(A.row, m)
    return sp.csr_matrix((np.repeat(A.data, m) * B.data[start], (r, np.repeat(A.col, m) * B.shape[1] + B.indices[start])), (A.shape[0], A.shape[1] * B.shape[1]))
