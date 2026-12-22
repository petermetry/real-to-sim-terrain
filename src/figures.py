import json
from plotstyle import *
from sil import *

here = os.path.dirname(os.path.abspath(__file__))
OUT, F = os.path.join(here, "..", "results"), os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
D = np.load(os.path.join(here, "..", "data", "site.npz"))
O = np.load(f"{OUT}/overview.npz")
z = D["z"].astype(float)
ex = (-HALF, HALF, -HALF, HALF)
hs = lambda q, c: (
    lambda gy, gx: np.clip((0.6 + 0.55 * (-gx + gy)) / np.sqrt(1 + gx**2 + gy**2), 0, 1)
)(*np.gradient(q, c))

fig, ax = plt.subplots(2, 3, figsize=(7.2, 5.0))
d = O["dsm"]
c = float(O["cell"]) * 3
L = float(O["x0"])
e = (L, -L, L, -L)
ax[0, 0].imshow(cv2.cvtColor(O["col"], cv2.COLOR_BGR2RGB), origin="lower", extent=e)
cam = O["cams"]
k = np.abs(cam[:, :2]).max(1) < -L
ax[0, 0].plot(*cam[k, :2].T, "^", color="w", mec="k", ms=4, mew=0.6)
ax[0, 0].add_patch(
    plt.Rectangle(
        (C0[0] - HALF, C0[1] - HALF), 2 * HALF, 2 * HALF, fill=False, ec=C["gold"], lw=1.5
    )
)
ax[0, 0].set(title="Mosaic and camera positions", ylabel="north [m]")
ax[0, 1].imshow(hs(np.nan_to_num(d, nan=np.nanmedian(d)), c), cmap="gray", origin="lower", extent=e)
ax[0, 1].set_title("Reconstructed surface")
im = ax[0, 2].imshow(O["mad"], cmap="viridis", vmin=0, vmax=0.5, origin="lower", extent=e)
ax[0, 2].set_title("Spread between pairs [m]")
fig.colorbar(im, ax=ax[0, 2], shrink=0.7, pad=0.02)
zz, mk, _ = add_rocks(z, 0.10, 0)
zc, _ = add_craters(zz, 25, 3)
ax[1, 0].imshow(hs(D["dsm"], RES), cmap="gray", origin="lower", extent=ex)
ax[1, 0].set(title="Site, with plants", ylabel="north [m]", xlabel="east [m]")
ax[1, 1].imshow(hs(z, RES), cmap="gray", origin="lower", extent=ex)
ax[1, 1].set(title="Plants removed", xlabel="east [m]")
ax[1, 2].imshow(hs(zc, RES), cmap="gray", origin="lower", extent=ex)
ax[1, 2].set(title="Rocks and craters added", xlabel="east [m]")
for a in ax[:, 1:].flat:
    a.set_yticklabels([])
fig.savefig(f"{F}/pipeline.png")
plt.close(fig)

alb = texture(D["col"], D["plants"], mk)
T = Terrain(zz.astype(np.float32), RES, alb)
s = sun_vector(75, 13)
p = np.array([14.0, -14.0])
e = np.array([*p, T.sample(T.z, *p) + 1.5])
y = np.radians(165)
I, r, _ = render(T, e, look_at(e, e + [np.cos(y), np.sin(y), -0.10]), 420, 720, 330, s, tmax=90)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), width_ratios=(1, 1, 1.65))
rd = lambda n: cv2.cvtColor(cv2.imread(f"{OUT}/{n}.jpg"), cv2.COLOR_BGR2RGB)
for a, im, t in (
    (ax[0], rd("heldout_photo"), "Photo kept out"),
    (ax[1], rd("heldout_render"), "Rendered from the model"),
    (
        ax[2],
        np.clip(np.nan_to_num(I) / np.nanpercentile(I, 98), 0, 1) ** 0.9,
        "Rover view of the enriched site, lunar light",
    ),
):
    a.imshow(im, cmap="gray")
    a.set_title(t)
    noaxis(a)
[letter(a, q) for a, q in zip(ax, "abc")]
fig.savefig(f"{F}/views.png")
plt.close(fig)

S = R["sil"]
KS = sorted({o[0] for o in S})
g = lambda k, i, gr, w: 100 * np.mean(
    [o[4] == w for o in S if o[0] == k and o[1] == i and o[7] == gr]
)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), width_ratios=(1.15, 1, 1))
ms, area = missions(z, 24, 5)
zr, _, _ = add_rocks(z, 0.10, 100, [q for m in ms[:4] for q in m])
TT = Terrain(zr.astype(np.float32), RES)
m = ms[int(np.argmax([drive(TT, *q, 0.4, n)[0] == "collision" for n, q in enumerate(ms[:4])]))]
ax[0].imshow(hs(zr, RES), cmap="gray", origin="lower", extent=ex)
Q = []
for gr, cc, ls, l in ((False, C["red"], "--", "before the fix"), (True, C["blue"], "-", "after")):
    o, _, P = drive(TT, *m, 0.4, ms.index(m), graded=gr)
    Q.append(P)
    ax[0].plot(*P.T, color=cc, lw=1.6, ls=ls, label=f"{l}: {o}")
    (o == "collision") and ax[0].plot(*P[-1], "X", color=C["red"], mec="w", ms=8)
Q = np.vstack([*Q, *m])
lo, hi = Q.min(0) - 5, Q.max(0) + 5
w = max(hi - lo) / 2
c_ = (lo + hi) / 2
ax[0].plot(*m[0], "o", color=C["gold"], mec="k", ms=5)
ax[0].plot(*m[1], "*", color=C["gold"], mec="k", ms=10)
ax[0].set(
    title="10 % rocks, 0.4 m margin",
    xlabel="east [m]",
    ylabel="north [m]",
    xlim=np.clip((c_[0] - w, c_[0] + w), -HALF, HALF),
    ylim=np.clip((c_[1] - w, c_[1] + w), -HALF, HALF),
)
ax[0].legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.85, edgecolor="none")
for i, gr, cc, mk_, ls, l in (
    (0.0, False, C["grey"], "s", ":", "no margin"),
    (0.2, False, C["orange"], "^", "--", "0.2 m, before the fix"),
    (0.4, False, C["red"], "v", "--", "0.4 m, before the fix"),
    (0.2, True, C["green"], "o", "-", "0.2 m, after"),
    (0.4, True, C["blue"], "D", "-", "0.4 m, after"),
):
    for a, w_ in ((ax[1], "goal"), (ax[2], "collision")):
        a.plot(
            range(len(KS)),
            [g(k, i, gr, w_) for k in KS],
            marker=mk_,
            ls=ls,
            color=cc,
            label=l,
            lw=1.3,
        )
for a, t in ((ax[1], "Goal reached [% of drives]"), (ax[2], "Collisions [% of drives]")):
    a.set(
        xticks=range(len(KS)),
        xticklabels=[f"{100 * k:g}" for k in KS],
        xlabel="ground covered by rocks [%]",
        title=t,
        ylim=(-3, 103),
    )
fig.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=3)
[letter(a, q) for a, q in zip(ax, "abc")]
fig.savefig(f"{F}/sil.png")
