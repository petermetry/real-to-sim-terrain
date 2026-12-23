"""Pictures from Gazebo.  usage: python gazebo_film.py FIGURES [FRAME_FOLDER LOG.json]
Writes gazebo.png (routes and outcomes) and, with the frames that gazebo_drive.py saved, gazebo.gif.
"""

import glob, json, sys
from plotstyle import *
from sil import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
z = np.load(os.path.join(here, "..", "data", "site.npz"))["z"].astype(float)
zz, _, _ = add_rocks(z, 0.10, 0)
hs = lambda q, c: (
    lambda gy, gx: np.clip((0.6 + 0.55 * (-gx + gy)) / np.sqrt(1 + gx**2 + gy**2), 0, 1)
)(*np.gradient(q, c))
ex = (-HALF, HALF, -HALF, HALF)
load = lambda n: json.load(open(f"{OUT}/{n}.json"))
still = {}
if len(sys.argv) > 3:
    fr = {c: sorted(glob.glob(f"{sys.argv[2]}/{c}_*.npy")) for c in ("chase", "front")}
    o = json.load(open(sys.argv[3]))[0]
    L = np.array(o["log"])
    n = min(map(len, fr.values()))
    fig = plt.figure(figsize=(8.0, 4.6), dpi=100)
    g = fig.add_gridspec(2, 2, width_ratios=(1.35, 1))
    A, B, D = fig.add_subplot(g[:, 0]), fig.add_subplot(g[0, 1]), fig.add_subplot(g[1, 1])
    tone = lambda q: (255 * np.clip(q / 255.0 * 1.5, 0, 1) ** 0.75).astype(np.uint8)
    a = A.imshow(tone(np.load(fr["chase"][0])))
    b = B.imshow(tone(np.load(fr["front"][0])))
    A.set_title("Gazebo, camera behind the rover")
    B.set_title("Rover camera")
    [noaxis(q) for q in (A, B, D)]
    D.imshow(hs(zz, RES), cmap="gray", origin="lower", extent=ex, alpha=0.6)
    P = np.array(load("gazebo_routes")["routes"][o["route"]]["path"])
    D.plot(*P.T, color=C["gold"], lw=3, alpha=0.8)
    ln = D.plot([], [], color=C["blue"], lw=1.6)[0]
    ro = D.plot([], [], "o", color="w", mec=C["blue"], mew=2, ms=6)[0]
    c, k = (P.min(0) + P.max(0)) / 2, max(np.ptp(P, axis=0)) / 2 + 3
    D.set(
        xlim=(c[0] - 1.6 * k, c[0] + 1.6 * k),
        ylim=(c[1] - k, c[1] + k),
        title="Gold: planned.  Blue: driven",
    )
    tx = A.text(0.0, -0.04, "", transform=A.transAxes, va="top", fontsize=9.5, linespacing=1.5)

    def draw(i):
        i *= 2
        t = float(os.path.basename(fr["chase"][i])[6:-4])
        a.set_data(tone(np.load(fr["chase"][i])))
        b.set_data(tone(np.load(fr["front"][i])))
        j = min(int(np.searchsorted(L[:, 0], t)), len(L) - 1)
        ln.set_data(L[: j + 1, 1], L[: j + 1, 2])
        ro.set_data([L[j, 1]], [L[j, 2]])
        tilt = np.degrees(np.arccos(np.cos(L[j, 4]) * np.cos(L[j, 5])))
        tx.set_text(
            f"{t:.0f} s,  {L[j, 8]:.0f} of {o['length']:.0f} m,  tilt {tilt:.0f} deg,  {100 * L[j, 7]:.0f} cm off the route\nLunar gravity, rigid-body physics, speed x 16"
        )

    movie(
        f"{F}/gazebo.gif",
        fig,
        draw,
        (n + 1) // 2,
        fps=10,
        colors=64,
        dither="none",
        hold=2,
        width=680,
    )
    plt.close(fig)
    still = {c: tone(np.load(fr[c][int(0.45 * n)])) for c in fr}
    cv2.imwrite(f"{OUT}/gazebo_still.png", np.hstack([still["chase"], still["front"]])[..., ::-1])
q = cv2.imread(f"{OUT}/gazebo_still.png")[..., ::-1]
fig = plt.figure(figsize=(7.2, 5.3))
g = fig.add_gridspec(2, 2, height_ratios=(1, 1.75))
for j, (t, I) in enumerate(
    (("The rover in Gazebo", q[:, : q.shape[1] // 2]), ("Its camera", q[:, q.shape[1] // 2 :]))
):
    a = fig.add_subplot(g[0, j])
    a.imshow(I)
    a.set_title(t)
    noaxis(a)
    letter(a, "ab"[j])
for j, (n_, t) in enumerate(
    (("_no_edge", "First version of the planner"), ("", "Kept 1.2 m away from the edge"))
):
    a = fig.add_subplot(g[1, j])
    a.imshow(hs(zz, RES), cmap="gray", origin="lower", extent=ex, alpha=0.75)
    O = load("gazebo_drives" + n_)
    bad = 0
    for o in O:
        L = np.array(o["log"])
        ok = o["outcome"] == "goal"
        bad += not ok
        a.plot(
            L[:, 1],
            L[:, 2],
            color=C["blue"] if ok else C["red"],
            lw=1.3,
            ls="-" if ok else "--",
            zorder=3 + (not ok),
        )
        if not ok:
            a.plot(*L[-1, 1:3], "X", color=C["red"], mec="w", ms=8, zorder=6, clip_on=False)
    a.set(
        title=f"{t}: {len(O) - bad} of {len(O)} arrive",
        xlim=(-HALF, HALF),
        ylim=(-HALF, HALF),
        xlabel="east [m]",
    )
    j == 0 and a.set_ylabel("north [m]")
    letter(a, "cd"[j])
    print(
        t,
        len(O) - bad,
        "of",
        len(O),
        "median distance off the route",
        np.median([np.median(np.array(o["log"])[:, 7]) for o in O]).round(3),
        "largest tilt of the drives that arrive",
        max(
            np.degrees(np.abs(np.array(o["log"])[:, 4:6]).max())
            for o in O
            if o["outcome"] == "goal"
        ).round(1),
        "total",
        round(sum(np.array(o["log"])[-1, 8] for o in O)),
        "m",
    )
fig.savefig(f"{F}/gazebo.png")
