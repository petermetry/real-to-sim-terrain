"""Plans routes in the exported world with the fixed software of sil.py and writes them for gazebo_drive.py.  Output: ../results/gazebo_routes.json"""

import json, sys
from sil import *

here = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(here, "..", "data", "site.npz"))["z"].astype(float)
zz, _, _ = add_rocks(z, 0.10, 0)  # the same rocks as in the Gazebo world
T = Terrain(zz.astype(np.float32), RES)
low = float(
    cv2.resize(z.astype(np.float32), (513, 513), interpolation=cv2.INTER_AREA).min()
)  # the height map starts at 0
out = []
edge = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2  # 0: as in run.py
for i, m in enumerate(missions(z, 24, 21)[0]):
    if footprint(T, m[0], np.arctan2(*(m[1] - m[0])[::-1]))[0] > CLEAR:
        print(i, "starts on a rock")
        continue
    o, L, P = drive(T, *m, 0.4, 300 + i, graded=True, edge=edge)
    print(i, o, round(L, 1), flush=True)
    if len(P) < 50:
        continue
    out.append(dict(outcome=o, path=P.round(3).tolist(), z0=float(T.sample(T.z, *m[0])) - low))
json.dump(
    dict(routes=out),
    open(
        os.path.join(
            here, "..", "results", "gazebo_routes.json" if edge else "gazebo_routes_no_edge.json"
        ),
        "w",
    ),
)
