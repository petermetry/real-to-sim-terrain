"""Drone photos -> camera poses (SfM) -> dense stereo -> georeferenced DEM, colour and vegetation mask.
usage: python reconstruct.py IMAGE_DIR WORK_DIR"""

import glob, json, os, shutil, sys, time
import cv2, numpy as np, pycolmap
from PIL import Image


def gps(path):
    e = Image.open(path)._getexif()[34853]
    d = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return np.array([d(e[2]), d(e[4]), float(e[6])])


def enu(g, o):
    return np.c_[
        (g[:, 1] - o[1]) * 111320 * np.cos(np.radians(o[0])),
        (g[:, 0] - o[0]) * 110574 * 1.0061,
        g[:, 2] - o[2],
    ]


def umeyama(a, b):
    """Similarity b = s R a + t."""
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((a - ma) ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def select(folder, center, radius):
    f = sorted(glob.glob(f"{folder}/*.jpg"))
    G = np.array([gps(x) for x in f])
    o = np.array([*center, np.median(G[:, 2])])
    P = enu(G, o)
    k = np.hypot(P[:, 0], P[:, 1]) < radius
    return [x for x, q in zip(f, k) if q], P[k], o


def sfm(files, work, width=1600):
    img = f"{work}/img"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(img)
    for f in files:
        a = cv2.imread(f)
        cv2.imwrite(
            f"{img}/{os.path.basename(f)}",
            cv2.resize(a, (width, width * a.shape[0] // a.shape[1]), interpolation=cv2.INTER_AREA),
            [1, 95],
        )
    db = f"{work}/db.db"
    o = pycolmap.FeatureExtractionOptions()
    o.num_threads = 2
    o.sift.max_num_features = 4000
    r = pycolmap.ImageReaderOptions()
    r.camera_model = "OPENCV"
    pycolmap.extract_features(
        db,
        img,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=r,
        extraction_options=o,
        device=pycolmap.Device.cpu,
    )
    pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
    M = pycolmap.incremental_mapping(db, img, work)
    return max(M.values(), key=lambda m: m.num_reg_images())


def stereo_pair(A, B, Ka, dist, Ra, ta, Rb, tb, zr):
    """Rectify, semi-global matching, triangulate.  Returns world points and colours.  zr: depth range from camera A."""
    h, w = A.shape[:2]
    R = Rb @ Ra.T
    t = (tb - R @ ta).astype(np.float64)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        Ka, dist, Ka, dist, (w, h), R, t.reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    vert = abs(P2[1, 3]) > abs(P2[0, 3])
    m1, m2 = (
        cv2.initUndistortRectifyMap(Ka, dist, r, p, (w, h), cv2.CV_32FC1)
        for r, p in ((R1, P1), (R2, P2))
    )
    a, b = cv2.remap(A, *m1, cv2.INTER_LINEAR), cv2.remap(B, *m2, cv2.INTER_LINEAR)
    base = P2[1, 3] if vert else P2[0, 3]
    sgn = -np.sign(base)
    f = P1[0, 0]
    dmax, dmin = abs(base) / zr[0], abs(base) / zr[1]
    if vert:
        a, b = cv2.transpose(a), cv2.transpose(b)
    if sgn < 0:
        a, b = a[:, ::-1].copy(), b[:, ::-1].copy()
    d0 = int(dmin) - 4
    nd = int(np.ceil((dmax - d0 + 8) / 16) * 16)
    G = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b)]
    S = cv2.StereoSGBM_create(
        d0,
        nd,
        5,
        P1=8 * 25,
        P2=32 * 25,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=200,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    D = S.compute(*G).astype(np.float32) / 16
    ok = D > d0 + 0.5
    v, u = np.nonzero(ok)
    d = D[ok]
    col = a[ok]
    W = a.shape[1]
    if sgn < 0:
        u = W - 1 - u
    x, y = (v, u) if vert else (u, v)
    Z = abs(base) / d
    X = np.c_[(x - P1[0, 2]) * Z / f, (y - P1[1, 2]) * Z / P1[1, 1], Z]
    Xw = (X @ R1 - ta) @ Ra
    return Xw, col, ok.mean()


if __name__ == "__main__":
    src, work = sys.argv[1:3]
    t = time.time()
    CENTER, RAD, CELL = (50.85450, 20.64738), 95.0, 0.15
    files, P, o = select(src, CENTER, RAD)
    print(len(files), "images")
    m = pycolmap.Reconstruction(f"{work}/0") if os.path.exists(f"{work}/0") else sfm(files, work)
    print(m.summary(), round(time.time() - t), flush=True)
    im = {i.name: i for i in m.images.values()}
    names = [os.path.basename(f) for f in files if os.path.basename(f) in im]
    idx = [os.path.basename(f) for f in files]
    C = np.array([im[n].projection_center() for n in names])
    W = np.array([P[idx.index(n)] for n in names])
    s, R, tr = umeyama(C, W)
    res = np.linalg.norm(s * C @ R.T + tr - W, axis=1)
    print("GPS residual [m]", np.median(res), "scale", s)
    cam = list(m.cameras.values())[0]
    fx, fy, cx, cy, *k = cam.params
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    dist = np.array(k)
    pose = {}
    for n in names:
        q = im[n].cam_from_world()
        r = q.rotation.matrix() @ R.T
        pose[n] = (r, s * q.translation - r @ tr)  # metric, east-north-up
    X3 = np.array([p.xyz for p in m.points3D.values() if p.track.length() >= 3])
    X3 = s * X3 @ R.T + tr
    zg = np.percentile(X3[:, 2], [1, 99])
    print("sparse", len(X3), zg)
    CC = {n: -pose[n][0].T @ pose[n][1] for n in names}
    pairs = []
    near = sorted(names, key=lambda n: np.hypot(CC[n][0] - 8, CC[n][1] + 15))
    hold = near[1:6:2]  # photos kept out of the surface, used to test rendered views
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            B = np.linalg.norm(CC[a] - CC[b])
            ang = np.degrees(np.arccos(np.clip(pose[a][0][2] @ pose[b][0][2], -1, 1)))
            H = CC[a][2] - np.median(X3[:, 2])
            if 0.12 * H < B < 0.45 * H and ang < 12 and a not in hold and b not in hold:
                pairs.append((B / H, a, b))
    pairs = sorted(pairs)[:: max(1, len(pairs) // 70)]
    I = {n: cv2.imread(f"{work}/img/{n}") for n in names}
    ng = int(2 * RAD * 0.8 / CELL)
    h0 = -RAD * 0.8
    layers = []
    colr = np.zeros((ng, ng, 3))
    cnt = np.zeros((ng, ng))
    for bh, a, b in pairs:
        H = CC[a][2]
        Xw, c, f = stereo_pair(
            I[a], I[b], K, dist, *pose[a], *pose[b], (H - zg[1] - 6, H - zg[0] + 6)
        )
        j, i = np.floor((Xw[:, 0] - h0) / CELL).astype(int), np.floor(
            (Xw[:, 1] - h0) / CELL
        ).astype(int)
        q = (
            (i >= 0)
            & (j >= 0)
            & (i < ng)
            & (j < ng)
            & (Xw[:, 2] > zg[0] - 6)
            & (Xw[:, 2] < zg[1] + 6)
        )
        if q.sum() < 20000:
            continue
        L = np.full(ng * ng, np.nan, np.float32)
        id_ = i[q] * ng + j[q]
        od = np.lexsort((Xw[q, 2], id_))
        ids, st, n_ = np.unique(id_[od], return_index=True, return_counts=True)
        L[ids] = Xw[q, 2][od][st + n_ // 2]
        layers.append(L.reshape(ng, ng))
        np.add.at(colr, (i[q], j[q]), c[q])
        np.add.at(cnt, (i[q], j[q]), 1)
    L = np.stack(layers)
    n = np.isfinite(L).sum(0)
    dsm = np.nanmedian(L, 0)
    mad = 1.4826 * np.nanmedian(np.abs(L - dsm), 0)
    dsm[n < 3] = np.nan
    colr /= np.maximum(cnt, 1)[..., None]
    np.savez_compressed(
        f"{work}/dsm.npz",
        dsm=dsm,
        mad=mad,
        n=n,
        col=colr.astype(np.uint8),
        cell=CELL,
        x0=h0,
        cams=np.array([CC[q] for q in names]),
        sparse=X3.astype(np.float32),
        K=K,
        dist=dist,
        hold=np.array(hold),
        hold_R=np.array([pose[n][0] for n in hold]),
        hold_t=np.array([pose[n][1] for n in hold]),
        origin=o,
    )
    q = ((X3[:, :2] - h0) / CELL).astype(int)
    k = ((q >= 0) & (q < ng)).all(1)
    e = dsm[q[k, 1], q[k, 0]] - X3[k, 2]
    e = e[np.isfinite(e)]
    json.dump(
        dict(
            held_out=len(hold),
            sparse_vs_dsm_median_m=float(np.median(np.abs(e))),
            sparse_vs_dsm_bias_m=float(np.median(e)),
            images=len(files),
            registered=len(names),
            points=m.num_points3D(),
            reproj_px=m.compute_mean_reprojection_error(),
            track=m.compute_mean_track_length(),
            gps_residual_m=float(np.median(res)),
            pairs=len(layers),
            cell=CELL,
            coverage=float(np.isfinite(dsm).mean()),
            mad_median=float(np.nanmedian(mad[n >= 5])),
            height=float(np.mean([c[2] for c in CC.values()]) - np.median(X3[:, 2])),
            gsd=float((np.mean([c[2] for c in CC.values()]) - np.median(X3[:, 2])) / fx),
            seconds=time.time() - t,
        ),
        open(f"{work}/stats.json", "w"),
        indent=1,
    )
    print(open(f"{work}/stats.json").read())
