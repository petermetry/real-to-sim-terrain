"""Software-in-the-loop drive: simulated stereo depth, local elevation map, hazard test, shortest-path planner, rover on the true surface."""

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    maximum_filter,
    minimum_filter,
    uniform_filter,
    map_coordinates,
)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from environment import *
from environment import Terrain
import lunar

W, H, FX, RANGE, G = 160, 96, 95.0, 9.0, 0.20
NG = int(2 * HALF / G)
CLEAR, SLOPE, HALF_L, HALF_W = (
    0.18,
    22.0,
    0.45,
    0.35,
)  # rover: 0.18 m clearance, 0.9 x 0.7 m footprint


def look(ter, p, yaw, r):
    """Depth image from 1.2 m height, returned as noisy world points."""
    e = np.array([*p, ter.sample(ter.z, *p) + 1.2])
    R = look_at(e, e + [np.cos(yaw), np.sin(yaw), -0.38])
    T = np.empty((H, W), np.float32)
    lunar._lib.raycast(
        ter.z,
        ter.n,
        ter.res,
        ter.x0,
        ter.x0,
        ter.zmax,
        e.astype(np.float32),
        np.ascontiguousarray(R, np.float32),
        FX,
        (W - 1) / 2,
        (H - 1) / 2,
        W,
        H,
        RANGE,
        0.04,
        T,
    )
    u, v = np.meshgrid(np.arange(W) - (W - 1) / 2, np.arange(H) - (H - 1) / 2)
    d = np.stack([u / FX, v / FX, np.ones_like(u)], -1)
    n = np.linalg.norm(d, axis=-1)
    ok = (T > 0.3) & (T < RANGE)
    z = T[ok] / n[ok]
    z = z + 0.0025 * z**2 * r.normal(size=len(z))
    return e + (d[ok] * z[:, None]) @ R.T


class Map:
    def __init__(self):
        self.hi, self.lo = np.full((NG, NG), -1e9), np.full((NG, NG), 1e9)
        self.n = np.zeros((NG, NG))
        self.s = np.zeros((NG, NG))

    def add(self, X):
        j, i = np.floor((X[:, 0] + HALF) / G).astype(int), np.floor((X[:, 1] + HALF) / G).astype(
            int
        )
        k = (i >= 0) & (j >= 0) & (i < NG) & (j < NG)
        id_ = i[k] * NG + j[k]
        z = X[k, 2]
        np.maximum.at(self.hi.ravel(), id_, z)
        np.minimum.at(self.lo.ravel(), id_, z)
        self.n += np.bincount(id_, minlength=NG * NG).reshape(NG, NG)
        self.s += np.bincount(id_, z, NG * NG).reshape(NG, NG)

    def hazard(self, inflate):
        """Step inside a 0.6 m window above the clearance, or a 1 m slope above the limit; grown by the safety margin."""
        seen = self.n > 0
        hi, lo = maximum_filter(np.where(seen, self.hi, -1e9), 3), minimum_filter(
            np.where(seen, self.lo, 1e9), 3
        )
        m = np.where(seen, self.s / np.maximum(self.n, 1), 0)
        w = uniform_filter(seen.astype(float), 5)
        f = uniform_filter(m, 5) / np.maximum(w, 0.05)
        gy, gx = np.gradient(f, G)
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        tilt = np.hypot(gx, gy) * 2 * G
        hz = seen & ((hi - lo - tilt > CLEAR) | ((sl > SLOPE) & (w > 0.6)))
        r = int(np.ceil(inflate / G))
        y, x = np.mgrid[-r : r + 1, -r : r + 1]
        return binary_dilation(hz, np.hypot(x, y) * G <= inflate + 0.01) if r else hz, seen


_id = np.arange(NG * NG).reshape(NG, NG)
_E = []
for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
    a = (slice(0, NG - di), slice(max(0, -dj), NG - max(0, dj)))
    b = (slice(di, NG), slice(max(0, dj), NG + min(0, dj)))
    _E.append((_id[a].ravel(), _id[b].ravel(), np.full(_id[a].size, G * np.hypot(di, dj))))
_I, _J, _D = (np.concatenate([e[k] for e in _E]) for k in range(3))


def _border(w):
    k = int(np.ceil(w / G))
    m = np.ones((NG, NG), bool)
    m[k:-k, k:-k] = False
    return m


def route(cost, s, g):
    c = cost.ravel()
    D, P = dijkstra(
        coo_matrix((_D * 0.5 * (c[_I] + c[_J]), (_I, _J)), (NG * NG,) * 2).tocsr(),
        directed=False,
        indices=s,
        return_predecessors=True,
    )
    if P[g] < 0:
        return None
    q = [g]
    while q[-1] != s:
        q.append(P[q[-1]])
    return q[::-1]


cell = lambda p: int((p[1] + HALF) / G) * NG + int((p[0] + HALF) / G)
centre = lambda k: np.array([(k % NG + 0.5) * G - HALF, (k // NG + 0.5) * G - HALF])


def footprint(ter, p, yaw):
    """What the rover body meets: largest obstacle above the plane through the wheels, and tilt of that plane."""
    a, b = np.meshgrid(np.linspace(-HALF_L, HALF_L, 10), np.linspace(-HALF_W, HALF_W, 8))
    x, y = p[0] + np.cos(yaw) * a - np.sin(yaw) * b, p[1] + np.sin(yaw) * a + np.cos(yaw) * b
    z = ter.sample(ter.z, x, y)
    A = np.c_[a.ravel(), b.ravel(), np.ones(a.size)]
    c = np.linalg.lstsq(A, z.ravel(), rcond=None)[0]
    r = z.ravel() - A @ c
    return r.max() - np.percentile(r, 20), np.degrees(np.arctan(np.hypot(c[0], c[1])))


def drive(ter, s, g, inflate, seed, step=1.0, limit=130.0, graded=False, edge=0.0, watch=None):
    """graded=False: the safety margin costs as much as the obstacle itself.  graded=True: the margin costs less with distance, the obstacle much more.
    edge: width [m] of a strip along the border of the site that the planner must not use.
    Returns outcome ('goal', 'collision', 'no path', 'too long'), length, path."""
    r = np.random.default_rng(seed)
    M = Map()
    p = np.array(s, float)
    g = np.array(g, float)
    yaw = np.arctan2(*(g - p)[::-1])
    path, L = [p.copy()], 0.0
    [M.add(look(ter, p, yaw + a, r)) for a in (-1.2, 0, 1.2)]
    while L < limit:
        if np.linalg.norm(g - p) < 1.0:
            return "goal", L, np.array(path)
        hz, seen = M.hazard(0 if graded else inflate)
        base = np.where(seen, 1.0, 1.6)
        cost = (
            np.where(
                hz,
                600.0,
                base
                + 20
                * np.clip(1 - (distance_transform_edt(~hz) * G - G) / max(inflate, 0.01), 0, 1)
                ** 1.5,
            )
            if graded
            else np.where(hz, 60.0, base)
        )
        c0 = cell(p)
        i, j = divmod(c0, NG)
        if edge:
            cost[_border(edge)] = 600.0
        cost[max(0, i - 2) : i + 3, max(0, j - 2) : j + 3] = np.minimum(
            cost[max(0, i - 2) : i + 3, max(0, j - 2) : j + 3], 3.0
        )
        q = route(cost, c0, cell(g))
        P = np.array([centre(k) for k in q])
        watch and watch(p, yaw, hz, seen, P, np.array(path), L)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        k = int(np.searchsorted(d, step)) + 1
        if all(cost.ravel()[q[1:4]] >= 60):
            return "no path", L, np.array(path)
        S = np.array([p, *P[1:k]])
        S = np.array([S[max(0, m - 1) : m + 2].mean(0) for m in range(len(S))]) if len(S) > 2 else S
        for a, b in zip([p, *S], S):
            if np.linalg.norm(b - a) < 1e-6:
                continue
            y = np.arctan2(*(b - a)[::-1])
            h, t = footprint(ter, b, y)
            L += np.linalg.norm(b - a)
            p = b
            path.append(b.copy())
            yaw = y
            if h > CLEAR + 0.04 or t > SLOPE + 8:
                return "collision", L, np.array(path)
        M.add(look(ter, p, yaw, r))
        f = P[min(len(P) - 1, k + 8)] - p
        yf = np.arctan2(*f[::-1])
        if abs((yf - yaw + np.pi) % (2 * np.pi) - np.pi) > 0.3:
            M.add(look(ter, p, yf, r))
    return "too long", L, np.array(path)


def missions(z, n, seed, dist=(28, 42)):
    """Start and goal pairs that are connected on the plant-free ground, so any failure comes from what was added."""
    t = Terrain(z.astype(np.float32), RES)
    r = np.random.default_rng(seed)
    k = int(G / RES * 1)
    f = gaussian_filter(z, 4)
    gy, gx = np.gradient(f, RES)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    S = cv2.resize(
        maximum_filter(sl, 13).astype(np.float32), (NG, NG), interpolation=cv2.INTER_AREA
    )
    ok = binary_dilation(S > SLOPE - 3, iterations=2)
    from scipy.ndimage import label

    lb, m = label(~ok)
    big = np.bincount(lb.ravel())[1:].argmax() + 1
    I = np.argwhere(lb == big)
    I = I[((I > 12) & (I < NG - 12)).all(1)]
    out = []
    while len(out) < n:
        a, b = I[r.integers(len(I), size=2)]
        d = np.linalg.norm(a - b) * G
        if dist[0] < d < dist[1]:
            out.append((centre(a[0] * NG + a[1]), centre(b[0] * NG + b[1])))
    return out, lb == big
