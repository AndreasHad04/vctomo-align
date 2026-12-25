"""finds a block of the old volume in the new one, to a small fraction of a voxel"""
import numpy as np
from scipy import fft, ndimage as ni

EDGE = 7                                                 # voxels round everything that is read, for the cubic interpolation


def region(q, a, half, reach):
    """box of the new volume (z y x, low corner and size) that a search round the places q (k, 3 z y x) needs"""
    r = (half + reach) * np.max(a) + EDGE
    lo = np.floor(q.min(0) - r).astype(int)
    return lo, np.ceil(q.max(0) + r).astype(int) + 1 - lo


def smooth(R):
    """cubic spline coefficients, and where the volume is masked out"""
    empty = R == 0
    R = R.astype(np.float32)
    if empty.any() and not empty.all():
        R[empty] = R[~empty].mean()
    return ni.spline_filter(R, 3, np.float32), empty


def look(C, start, a, n, order=3):
    return ni.affine_transform(C, a, start, (n,) * 3, np.float32, order, 'nearest', prefilter=False)


def correlate(B, W):
    """normalised cross correlation of the block with every place in the larger W, from -r to r"""
    r, n = (W.shape[0] - B.shape[0]) // 2, B.size
    size = [fft.next_fast_len(k, real=True) for k in W.shape]
    b, f = (B - B.mean()) / B.std(), lambda x: fft.rfftn(x, size)
    W = W - W.mean()
    c = fft.irfftn(f(W) * np.conj(f(b)), size)[:2 * r + 1, :2 * r + 1, :2 * r + 1] / n

    def box(x):
        x = np.pad(x.astype(np.float64), ((1, 0),) * 3).cumsum(0).cumsum(1).cumsum(2)
        k = B.shape[0]
        for ax in range(3):
            x = np.take(x, range(k, x.shape[ax]), ax) - np.take(x, range(0, x.shape[ax] - k), ax)
        return x / n
    m = box(W)
    return c / np.sqrt(np.maximum(box(W * W) - m * m, 1e-3))


def peak(c):
    """sub-voxel top (parabola on each axis), its height, and the highest value 4 voxels or more away from it"""
    r, i = c.shape[0] // 2, np.array(np.unravel_index(c.argmax(), c.shape))
    if i.min() == 0 or i.max() == 2 * r:
        return None
    d = []
    for ax in np.eye(3, dtype=int):
        l, m, h = c[tuple(i - ax)], c[tuple(i)], c[tuple(i + ax)]
        d.append(0.5 * (l - h) / (l - 2 * m + h))
    far = c.copy()
    far[tuple(slice(max(k - 3, 0), k + 4) for k in i)] = -1
    return i - r + np.array(d), float(c[tuple(i)]), float(far.max())


def settle(C, empty, start, a, B, use, s, rounds=10, halves=None):
    """moves the block by small steps (least squares on shift, gain and offset, which is the top of the normalised correlation).
    Returns the shift, the correlation there, and the shifts of the two halves of the block."""
    n, b, w = B.shape[0], B, use
    done = False
    for _ in range(rounds):
        N = look(C, start + a * (s - 1), a, n + 2)
        if empty is not None:
            w = use & (look(empty, start + a * s, a, n, 1) < 0.01)
        if w.sum() < 0.6 * w.size:
            return None
        g = [(N[2:, 1:-1, 1:-1] - N[:-2, 1:-1, 1:-1]) / 2, (N[1:-1, 2:, 1:-1] - N[1:-1, :-2, 1:-1]) / 2, (N[1:-1, 1:-1, 2:] - N[1:-1, 1:-1, :-2]) / 2]
        X = np.stack([N[1:-1, 1:-1, 1:-1][w], *(k[w] for k in g), np.ones(int(w.sum()), np.float32)], 1).astype(np.float64)
        y = b[w].astype(np.float64)
        q = np.linalg.solve(X.T @ X, X.T @ y)
        if q[0] <= 0:
            return None
        d = q[1:4] / q[0]
        if done or np.abs(d).max() > 3:
            break
        s = s + np.clip(d, -1, 1)
        done = np.abs(d).max() < 0.003
    if not done:
        return None
    r = np.corrcoef(X[:, 0], y)[0, 1]
    out = []
    for h in halves or ():
        k = h[w]
        q = np.linalg.solve(X[k].T @ X[k], X[k].T @ y[k])
        out.append(s + q[1:4] / q[0])
    return s, float(r), out


def board(n, cell):
    """the block cut in two halves like a chess board, both with the same middle"""
    i = np.indices((n,) * 3) // cell
    h = i.sum(0) % 2 == 0
    return h, ~h


def normal(B):
    """direction across the sheets, x y z: the main direction of the gradient"""
    g = np.stack([k.ravel() for k in np.gradient(ni.gaussian_filter(B.astype(np.float32), 1.5))][::-1])
    w, v = np.linalg.eigh(g @ g.T)
    return v[:, 2], float((w[2] - w[1]) / w[2])


def measure(B, C, empty, Rlo, p, lo, starts, a, reach, halves):
    """B: block of the old volume with its low corner at lo (z y x), p: the place x y z it stands for, starts: where transforms put p in the new volume (k, 3, x y z),
    a: how many new voxels one old voxel is long (z y x). Returns per start where p is found (x y z), the correlation, the runner-up of the search, the halves."""
    n, out = B.shape[0], []
    use = B > 0
    if use.mean() < 0.6 or B[use].std() < 4:
        return None
    F = B.astype(np.float32)
    F[~use] = F[use].mean()
    E = empty.astype(np.float32) if empty.any() else None
    for k, q in enumerate(np.asarray(starts)[:, ::-1]):
        start = q + a * (lo - p[::-1]) - Rlo                      # where the first voxel of the block lies in the box of the new volume
        t = peak(correlate(F, look(C, start - a * reach, a, n + 2 * reach)))
        if t is None:
            out.append(None)
            continue
        r = settle(C, E, start, a, F, use, t[0], halves=halves if k == 0 else None)
        out.append(r and dict(found=(q + a * r[0])[::-1], corr=r[1], top=t[1], second=t[2], coarse=(q + a * t[0])[::-1], halves=[(q + a * h)[::-1] for h in r[2]]))
    return out
