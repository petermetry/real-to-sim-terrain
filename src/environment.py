"""From a real drone reconstruction to a planetary test site: remove plants, add rocks and craters, export for Gazebo."""

import json, os, sys
import cv2, numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    grey_opening,
    map_coordinates,
    binary_dilation,
    zoom,
)
from lunar import Terrain, crater_profile, sun_vector, render, look_at, shade

HALF, RES = 32.0, 0.08
C0 = (8.0, -15.0)  # simulated site: 64 m x 64 m around the quarry floor


def ground(dsm, col, cell):
    """Bare ground: cells that are green and stand above a morphological opening are plants; fill them from the surface around them."""
    seen = np.isfinite(dsm)
    ix = distance_transform_edt(~seen, return_distances=False, return_indices=True)
    z = dsm[tuple(ix)]
    c = col[tuple(ix)].astype(np.float32)
    c = cv2.GaussianBlur(c, (0, 0), 1.0)
    s = c.sum(-1) + 1
    exg = (2 * c[..., 1] - c[..., 0] - c[..., 2]) / s
    zs = cv2.medianBlur(z.astype(np.float32), 5)
    green = exg > 0.05
    plants = np.zeros_like(green)
    for r in (2.0, 5.0):
        k = int(r / cell) | 1
        o = grey_opening(gaussian_filter(zs, 1), size=(k, k))
        plants |= green & (zs - o > 0.18 + 0.10 * r)
    plants = binary_dilation(plants, iterations=2)
    w = (~plants).astype(float)
    out = zs.copy()
    acc, wt = np.zeros_like(out, float), np.zeros_like(out, float)
    for sg in (2, 5, 12, 30):
        f = gaussian_filter(zs * w, sg)
        g = gaussian_filter(w, sg)
        a = (g > 0.15) & (wt == 0)
        acc[a], wt[a] = (f / np.maximum(g, 1e-9))[a], 1
    out[plants] = np.where(wt[plants] > 0, acc[plants], zs[plants])
    out = np.where(plants, gaussian_filter(out, 2), out)
    return out, plants, green, seen


def crop(a, cell, x0, order=1):
    g = np.arange(-HALF, HALF, RES) + RES / 2
    X, Y = np.meshgrid(g + C0[0], g + C0[1])
    return map_coordinates(
        a, [(Y - x0) / cell - 0.5, (X - x0) / cell - 0.5], order=order, mode="nearest"
    )


def add_craters(z, n, seed, dmax=9.0):
    r = np.random.default_rng(seed)
    z = z.copy()
    ax = (np.arange(len(z)) - (len(z) - 1) / 2) * RES
    out = []
    for D in sorted((1.5**-2 - r.random(n) * (1.5**-2 - dmax**-2)) ** -0.5)[::-1]:
        x, y, f = *r.uniform(-HALF, HALF, 2), r.beta(1.3, 1.8)
        d = np.hypot(ax[None] - x, ax[:, None] - y) / (D / 2)
        m = d < 3.2
        z[m] += crater_profile(d[m], D, f)
        out.append((x, y, D, f))
    return z, np.array(out)


def rock_diameters(k, area, r, dmin=0.15, dmax=2.0):
    """Golombek and Rapp: cumulative area covered by rocks larger than D is k exp(-q D), q = 1.79 + 0.152 / k."""
    q = 1.79 + 0.152 / k
    D = np.linspace(dmin, dmax, 600)
    n = k * q * np.exp(-q * D) / (np.pi * D**2 / 4)
    c = np.r_[0, np.cumsum(0.5 * (n[1:] + n[:-1]) * np.diff(D))]
    return np.interp(r.random(r.poisson(c[-1] * area)) * c[-1], c, D)


def add_rocks(z, k, seed, clear=()):
    """Half-buried ellipsoids that follow the slope they lie on.  Points in `clear` keep 1.5 m free of rocks.
    Returns surface, mask and the list (x, y, z, D, height, yaw, axis ratio)."""
    r = np.random.default_rng(seed)
    out, L = z.copy(), []
    mask = np.zeros(z.shape, bool)
    n = len(z)
    ax = (np.arange(n) - (n - 1) / 2) * RES
    if k <= 0:
        return out, mask, np.zeros((0, 7))
    for D in rock_diameters(k, (2 * HALF) ** 2, r):
        x, y = r.uniform(-HALF, HALF, 2)
        H, e, th = D * r.uniform(0.4, 0.75), r.uniform(0.7, 1), r.uniform(0, np.pi)
        i0, i1 = np.searchsorted(ax, [y - 0.6 * D, y + 0.6 * D])
        j0, j1 = np.searchsorted(ax, [x - 0.6 * D, x + 0.6 * D])
        if i1 <= i0 or j1 <= j0 or any(np.hypot(x - q[0], y - q[1]) < 1.5 + D / 2 for q in clear):
            continue
        X, Y = ax[None, j0:j1] - x, ax[i0:i1, None] - y
        u, v = np.cos(th) * X + np.sin(th) * Y, (-np.sin(th) * X + np.cos(th) * Y) / e
        q = np.hypot(u, v) / (D / 2)
        s = z[i0:i1, j0:j1]
        m = q < 1
        t = s + H * np.sqrt(np.clip(1 - q**3, 0, 1))
        out[i0:i1, j0:j1] = np.where(m, np.maximum(out[i0:i1, j0:j1], t), out[i0:i1, j0:j1])
        mask[i0:i1, j0:j1] |= m
        L.append(
            (
                x,
                y,
                float(z[min(n - 1, i0 + (i1 - i0) // 2), min(n - 1, j0 + (j1 - j0) // 2)]),
                D,
                H,
                th,
                e,
            )
        )
    return out, mask, np.array(L)


def texture(col, plants, mask=None, seed=0):
    """Grey regolith-like albedo that keeps the light and dark pattern of the real ground."""
    g = cv2.GaussianBlur(col.astype(np.float32).mean(-1), (0, 0), 1)
    m = ~plants
    low = gaussian_filter(np.where(m, g, 0), 25) / np.maximum(
        gaussian_filter(m.astype(float), 25), 1e-3
    )
    t = np.where(m, g / np.maximum(low, 1), 1.0)
    t = gaussian_filter(t, 0.8)
    r = np.random.default_rng(seed)
    a = 0.12 * np.clip(
        1 + 0.5 * (t - 1) + 0.04 * gaussian_filter(r.normal(size=t.shape), 1.5) * 3, 0.5, 1.8
    )
    if mask is not None:
        a = np.where(mask, a * 1.25, a)
    return a.astype(np.float32)


def export_gazebo(folder, z, alb, rocks, dmin=0.30, n=513, sun=(140, 25)):
    """World for Gazebo Sim: 16-bit height map of the ground, grey texture, one static ellipsoid per rock above dmin."""
    os.makedirs(folder, exist_ok=True)
    g = cv2.resize(z.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    lo, hi = float(g.min()), float(g.max())
    H = np.round((g - lo) / (hi - lo) * 65535).astype(np.uint16)
    cv2.imwrite(f"{folder}/height.png", H[::-1])
    # Gazebo reads a grey picture as red only, so the texture needs three channels; the normal map is flat
    q = np.clip(alb[::-1] / 0.24 * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(f"{folder}/ground.png", cv2.merge([q, q, q]))
    cv2.imwrite(f"{folder}/normal.png", np.full((16, 16, 3), (255, 128, 128), np.uint8))
    s = sun_vector(*sun)
    L = 2 * HALF
    X = []
    for i, (x, y, zz, D, h, th, e) in enumerate(r for r in rocks if r[3] >= dmin):
        ge = f"<geometry><ellipsoid><radii>{D/2:.3f} {D*e/2:.3f} {h:.3f}</radii></ellipsoid></geometry>"
        X.append(
            f'    <model name="rock_{i}"><static>true</static><pose>{x:.3f} {y:.3f} {zz-lo:.3f} 0 0 {th:.3f}</pose><link name="link"><collision name="c">{ge}</collision><visual name="v">{ge}<material><ambient>0.35 0.34 0.32 1</ambient><diffuse>0.45 0.44 0.42 1</diffuse></material></visual></link></model>'
        )
    hm = (
        lambda extra: f"<geometry><heightmap><uri>height.png</uri><size>{L} {L} {hi-lo:.4f}</size><pos>0 0 0</pos>{extra}</heightmap></geometry>"
    )
    w = f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="wietrznia_planetary">
    <gravity>0 0 -1.62</gravity>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <scene><ambient>0.02 0.02 0.02 1</ambient><background>0 0 0 1</background><shadows>true</shadows><sky></sky></scene>
    <light type="directional" name="sun"><cast_shadows>true</cast_shadows><diffuse>1 1 0.97 1</diffuse><specular>0.05 0.05 0.05 1</specular><direction>{-s[0]:.4f} {-s[1]:.4f} {-s[2]:.4f}</direction></light>
    <model name="terrain"><static>true</static><link name="link"><collision name="c">{hm("")}</collision><visual name="v">{hm(f"<texture><diffuse>ground.png</diffuse><normal>normal.png</normal><size>{L}</size></texture>")}</visual></link></model>
""".replace("<sky></sky>", "") + "\n".join(X) + "\n  </world>\n</sdf>\n"
    open(f"{folder}/wietrznia.sdf", "w").write(w)
    q = H.astype(float) / 65535 * (hi - lo) + lo
    return dict(
        rocks=len(X),
        height_range=hi - lo,
        quantisation_mm=(hi - lo) / 65535 * 1000,
        rms_vs_dem=float(
            np.sqrt(
                (
                    (
                        cv2.resize(
                            q.astype(np.float32), z.shape[::-1], interpolation=cv2.INTER_LINEAR
                        )
                        - z
                    )
                    ** 2
                ).mean()
            )
        ),
    )
