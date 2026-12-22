"""usage: python run.py [WORK_DIR/dsm.npz]   Without the argument it starts from ../data/site.npz, the reconstructed ground that ships with the repository."""

import sys, time
from concurrent.futures import ProcessPoolExecutor
from sil import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
DATA = os.path.join(here, "..", "data", "site.npz")
cv2.setNumThreads(1)
KS, INF, NSITE, NM = (0, 0.025, 0.05, 0.10, 0.20), (0.0, 0.2, 0.4), 6, 4


def job(a):
    k, inf, s, gr = a
    z = np.load(DATA)["z"].astype(np.float32)
    ms = missions(z, NSITE * NM, 5)[0][s * NM : (s + 1) * NM]
    zz, _, R = add_rocks(z, k, 100 + s, [p for m in ms for p in m])
    T = Terrain(zz.astype(np.float32), RES)
    return [
        (
            k,
            inf,
            s,
            i,
            *drive(T, *m, inf, 7 * s + i, graded=gr)[:2],
            float(np.linalg.norm(m[0] - m[1])),
            gr,
        )
        for i, m in enumerate(ms)
    ]


def render_check(Z, folder):
    """Render the reconstruction from the poses of photos that did not contribute to the surface and correlate with the real photos."""
    d, cell, x0 = Z["dsm"], float(Z["cell"]), float(Z["x0"])
    seen = np.isfinite(d)
    ix = distance_transform_edt(~seen, return_distances=False, return_indices=True)
    z = d[tuple(ix)].astype(np.float32)
    col = Z["col"][tuple(ix)].astype(np.float32)
    T = Terrain(z, cell)
    off = x0 + (len(z) - 1) / 2 * cell + cell / 2
    out = []
    for n, R, t in zip(Z["hold"], Z["hold_R"], Z["hold_t"]):
        I = cv2.imread(f"{folder}/img/{n}")
        h, w = I.shape[:2]
        Kn = Z["K"].copy()
        f = 0.5 * (Kn[0, 0] + Kn[1, 1])
        Kn[0, 0] = Kn[1, 1] = f
        Kn[0, 2], Kn[1, 2] = (w - 1) / 2, (h - 1) / 2
        U = cv2.undistort(I, Z["K"], Z["dist"], None, Kn)
        s = 4
        ws, hs = w // s, h // s
        U = cv2.resize(U, (ws, hs), interpolation=cv2.INTER_AREA)
        c = -R.T @ t - [off, off, 0]
        r = np.empty((hs, ws), np.float32)
        lunar._lib.raycast(
            T.z,
            T.n,
            T.res,
            T.x0,
            T.x0,
            T.zmax,
            c.astype(np.float32),
            np.ascontiguousarray(R.T, np.float32),
            f / s,
            (ws - 1) / 2,
            (hs - 1) / 2,
            ws,
            hs,
            400.0,
            0.05,
            r,
        )
        u, v = np.meshgrid(np.arange(ws) - (ws - 1) / 2, np.arange(hs) - (hs - 1) / 2)
        q = np.stack([u * s / f, v * s / f, np.ones_like(u)], -1)
        q = q / np.linalg.norm(q, axis=-1, keepdims=True) @ R
        X = c + q * r[..., None]
        lim = -T.x0 - 1
        ok = (
            (r > 0)
            & (T.sample(seen.astype(float), X[..., 0], X[..., 1]) > 0.5)
            & (np.abs(X[..., 0]) < lim)
            & (np.abs(X[..., 1]) < lim)
        )
        V = np.stack(
            [
                np.where(
                    ok,
                    T.sample(col[..., b], np.where(ok, X[..., 0], 0), np.where(ok, X[..., 1], 0)),
                    0,
                )
                for b in range(3)
            ],
            -1,
        )
        a, b = (cv2.GaussianBlur(x.astype(np.float32).mean(-1), (0, 0), 1)[ok] for x in (U, V))
        out.append((float(np.corrcoef(a, b)[0, 1]), float(ok.mean()), U, V.astype(np.uint8), ok))
        print("held-out", n, round(out[-1][0], 3), flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    if len(sys.argv) > 1:
        W = os.path.dirname(sys.argv[1])
        Z = np.load(sys.argv[1])
        cell, x0 = float(Z["cell"]), float(Z["x0"])
        g, pl, green, seen = ground(Z["dsm"], Z["col"], cell)
        z = crop(g, cell, x0)
        col = np.stack(
            [
                crop(np.where(Z["col"].sum(-1) > 0, Z["col"][..., b], 120).astype(float), cell, x0)
                for b in range(3)
            ],
            -1,
        )
        P = crop(pl.astype(float), cell, x0) > 0.5
        os.makedirs(os.path.dirname(DATA), exist_ok=True)
        np.savez_compressed(
            DATA,
            z=np.round(z - z.mean(), 3).astype(np.float32),
            col=col.astype(np.uint8),
            plants=P,
            dsm=np.round(crop(np.where(seen, Z["dsm"], g), cell, x0) - z.mean(), 3).astype(
                np.float32
            ),
            res=RES,
        )
        H = render_check(Z, W)
        k = int(np.argmax([h[0] for h in H]))
        [
            cv2.imwrite(f"{OUT}/{a}.jpg", b, [1, 90])
            for a, b in (("heldout_photo", H[k][2]), ("heldout_render", H[k][3]))
        ]
        full = np.where(seen, Z["dsm"], np.nan)
        np.savez_compressed(
            f"{OUT}/overview.npz",
            dsm=full[::3, ::3].astype(np.float32),
            col=cv2.resize(Z["col"], None, fx=1 / 2, fy=1 / 2, interpolation=cv2.INTER_AREA),
            mad=Z["mad"][::3, ::3].astype(np.float32),
            cams=Z["cams"],
            x0=x0,
            cell=cell,
        )
        json.dump(
            dict(
                json.load(open(f"{W}/stats.json")),
                plants=float(pl[seen].mean()),
                heldout_correlation=[h[0] for h in H],
            ),
            open(f"{OUT}/reconstruction.json", "w"),
            indent=1,
        )
    D = np.load(DATA)
    z = D["z"].astype(float)
    zz, m, R = add_rocks(z, 0.10, 0)
    alb = texture(D["col"], D["plants"])
    res["gazebo"] = export_gazebo(os.path.join(here, "..", "gazebo"), z, alb, R)
    print(res["gazebo"], flush=True)
    s = lambda q, b: np.degrees(
        np.arctan(np.hypot(*np.gradient(gaussian_filter(q, b / RES / 2.355), RES)))
    )
    res["slopes"] = {
        str(k): [float(np.percentile(s(add_rocks(z, k, 0)[0], 0.5), p)) for p in (50, 90, 99)]
        for k in KS
    }
    A = missions(z, 1, 0)[1]
    res["drivable"] = float(A.mean())
    from scipy.ndimage import maximum_filter, minimum_filter

    w = int(0.6 / RES) | 1
    tilt = lambda q: np.hypot(*np.gradient(gaussian_filter(q, 4), RES)) * w * RES
    Dv = cv2.resize(A.astype(np.uint8), z.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    res["blocked"] = {
        str(k): float(
            (((maximum_filter(q, w) - minimum_filter(q, w) - tilt(q)) > CLEAR)[Dv]).mean()
        )
        for k in KS
        for q in [add_rocks(z, k, 0)[0]]
    }
    print(res, flush=True)
    J = [(k, i, s_, False) for k in KS for i in INF for s_ in range(NSITE)] + [
        (k, i, s_, True) for k in KS for i in INF[1:] for s_ in range(NSITE)
    ]
    O = []
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 2))) as ex:
        for r in ex.map(job, J):
            O += r
            print(r[0][:3], r[0][7], [x[4] for x in r], round(time.time() - t0), flush=True)
    res["sil"] = O
    json.dump(res, open(f"{OUT}/results.json", "w"))
    for g in (0, 1):
        for k in KS:
            print(
                "graded" if g else "uniform",
                k,
                {
                    i: (
                        sum(o[4] == "goal" for o in O if o[0] == k and o[1] == i and o[7] == g),
                        sum(
                            o[4] == "collision" for o in O if o[0] == k and o[1] == i and o[7] == g
                        ),
                    )
                    for i in INF[g:]
                },
            )
