"""A flight over the reconstructed quarry (../figures/flyover.gif) and one drive of the test software (../figures/drive.gif).  About 2 min."""

import sys
from plotstyle import *
from sil import *

here = os.path.dirname(os.path.abspath(__file__))
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
D = np.load(os.path.join(here, "..", "data", "site.npz"))
z = D["z"].astype(float)


def cast(T, e, R, f, w, h, far=150.0):
    r = np.empty((h, w), np.float32)
    lunar._lib.raycast(
        T.z,
        T.n,
        T.res,
        T.x0,
        T.x0,
        T.zmax,
        np.asarray(e, np.float32),
        np.ascontiguousarray(R, np.float32),
        f,
        (w - 1) / 2,
        (h - 1) / 2,
        w,
        h,
        far,
        0.05,
        r,
    )
    u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    q = np.stack([u / f, v / f, np.ones_like(u)], -1)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True) @ np.asarray(R).T
    return r, np.asarray(e) + q * r[..., None]


def flyover():
    w, h = 640, 360
    zz, mk, _ = add_rocks(z, 0.10, 0)
    zc, _ = add_craters(zz, 25, 3)
    A = Terrain(D["dsm"].astype(np.float32), RES)  # as photographed, with plants
    B = Terrain(
        zc.astype(np.float32), RES, texture(D["col"], D["plants"], mk)
    )  # as a planetary site
    sun = sun_vector(230, 28)
    lit = B.shadow(sun)
    col = D["col"].astype(np.float32) / 255
    fig = plt.figure(figsize=(6.4, 3.6), dpi=100)
    q = fig.add_axes((0, 0, 1, 1))
    q.axis("off")
    im = q.imshow(np.zeros((h, w, 3)))
    tx = q.text(12, 26, "", color="w", fontsize=11, bbox=dict(fc="k", ec="none", pad=3))
    n = 56

    def draw(i):
        first = i < n // 2
        th = np.radians(
            -5 - 50 * np.cos(2 * np.pi * (i + 0.5) / n)
        )  # there as photographed, back as a planet
        e = np.array([44 * np.cos(th), 44 * np.sin(th), float(np.median(z)) + 30])
        R = look_at(e, np.array([0, 0, float(np.median(z)) - 2]))
        T = A if first else B
        r, X = cast(T, e, R, 520.0, w, h)
        ok = (r > 0) & (np.abs(X[..., 0]) < HALF - 0.2) & (np.abs(X[..., 1]) < HALF - 0.2)
        o = np.zeros((h, w, 3), np.float32)
        P = X[ok]
        if first:
            o[ok] = np.stack([T.sample(col[..., b], P[:, 0], P[:, 1]) for b in (2, 1, 0)], -1)
        else:
            d = e - P
            s = shade(
                T, sun, d / np.linalg.norm(d, axis=1, keepdims=True), P[:, 0], P[:, 1], lit
            ) + 0.02 * T.sample(T.albedo, P[:, 0], P[:, 1])
            o[ok] = (np.clip(s / np.percentile(s, 97), 0, 1) ** 0.8)[:, None]
        im.set_data(np.clip(o, 0, 1))
        tx.set_text(
            "Reconstructed from 31 drone photos"
            if first
            else "Plants removed, rocks and craters added, lunar light"
        )

    movie(f"{F}/flyover.gif", fig, draw, n, fps=7, colors=72, dither="none", hold=0, width=480)
    plt.close(fig)


def drive_film():
    zz, _, _ = add_rocks(z, 0.10, 0)
    T = Terrain(zz.astype(np.float32), RES, texture(D["col"], D["plants"]))
    m = missions(z, 24, 21)[0][20]  # one of the routes that also runs in Gazebo
    S = []
    o, L, P = drive(
        T, *m, 0.4, 320, graded=True, edge=1.2, watch=lambda *a: S.append([np.copy(q) for q in a])
    )
    print("drive", o, round(L, 1), "m,", len(S), "plans")
    sun = sun_vector(230, 28)
    lit = T.shadow(sun)
    hs = lambda q, c: (
        lambda gy, gx: np.clip((0.6 + 0.55 * (-gx + gy)) / np.sqrt(1 + gx**2 + gy**2), 0, 1)
    )(*np.gradient(q, c))
    fig = plt.figure(figsize=(8.0, 4.2), dpi=100)
    g = fig.add_gridspec(2, 2, width_ratios=(1.12, 1), height_ratios=(1, 0.35))
    A, B, N_ = fig.add_subplot(g[0, 0]), fig.add_subplot(g[:, 1]), fig.add_subplot(g[1, 0])
    w, h = 400, 240
    im = A.imshow(np.zeros((h, w)), cmap="gray", vmin=0, vmax=1)
    A.set_title("What the rover sees")
    noaxis(A)
    noaxis(N_)
    ex = (-HALF, HALF, -HALF, HALF)
    B.imshow(hs(zz, RES), cmap="gray", origin="lower", extent=ex, alpha=0.35)
    mp = B.imshow(np.zeros((NG, NG, 4)), origin="lower", extent=ex)
    rt = B.plot([], [], color=C["gold"], lw=1.6)[0]
    pa = B.plot([], [], color=C["blue"], lw=2)[0]
    ro = B.plot([], [], "o", color="w", mec=C["blue"], mew=2, ms=7)[0]
    B.plot(*m[1], "*", color=C["gold"], mec="k", ms=13)
    c = (np.array(m[0]) + m[1]) / 2
    k = max(abs(np.array(m[0]) - m[1])) / 2 + 7
    B.set(
        xlim=np.clip((c[0] - k, c[0] + k), -HALF, HALF),
        ylim=np.clip((c[1] - k, c[1] + k), -HALF, HALF),
        title="Map built on the way",
    )
    noaxis(B)
    N_.legend(
        [
            plt.Rectangle((0, 0), 1, 1, fc="w", ec="#888"),
            plt.Rectangle((0, 0), 1, 1, fc=C["red"]),
            plt.Rectangle((0, 0), 1, 1, fc="#A9A9A9"),
            pa,
            rt,
        ],
        ["seen, safe", "seen, hazard", "not seen yet", "driven", "planned"],
        loc="upper left",
        ncol=3,
        fontsize=8,
    )
    tx = N_.text(0.02, 0.12, "", transform=N_.transAxes, fontsize=9)

    see = lambda p, yaw: (
        lambda e: render(
            T, e, look_at(e, e + [np.cos(yaw), np.sin(yaw), -0.30]), 260.0, w, h, sun, lit, tmax=90
        )[0]
    )(np.array([*p, T.sample(T.z, *p) + 1.2]))
    white = np.median(
        [np.nanpercentile(see(q[0], q[1]), 98) for q in S[::8]]
    )  # one exposure for the whole film

    def draw(i):
        p, yaw, hz, seen, Q, path, L = S[min(2 * i, len(S) - 1)]
        I = see(p, yaw)
        im.set_data(np.clip(np.nan_to_num(I) / white, 0, 1) ** 0.8)
        a = np.zeros((NG, NG, 4))
        a[seen] = (1, 1, 1, 0.45)
        a[hz] = (*matplotlib.colors.to_rgb(C["red"]), 0.9)
        mp.set_data(a)
        rt.set_data(*Q.T)
        pa.set_data(*path.T)
        ro.set_data([p[0]], [p[1]])
        tx.set_text(f"{float(L):.0f} m driven, {100 * seen.mean():.0f} % of the site seen")

    movie(
        f"{F}/drive.gif",
        fig,
        draw,
        (len(S) + 1) // 2,
        fps=6,
        colors=96,
        dither="bayer:bayer_scale=4",
        hold=2,
    )


if __name__ == "__main__":
    flyover()
    drive_film()
