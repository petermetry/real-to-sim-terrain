"""Drives a four-wheel rover through the exported world in Gazebo Sim (gz-sim 8, with its Python bindings).

usage: python gazebo_drive.py ROUTES.json OUT.json [frame folder] [route number]
ROUTES.json holds the routes that sil.py planned in the same world, see gazebo_routes.py.  With a frame folder the cameras are switched on.
"""

import json, os, re, sys, time
import numpy as np

os.environ["GZ_PARTITION"] = (
    f"rover_{os.getpid()}"  # keeps two runs on one computer from steering each other
)
from gz.math7 import Pose3d
from gz.msgs10.image_pb2 import Image
from gz.msgs10.twist_pb2 import Twist
from gz.sim8 import Link, Model, TestFixture, World, world_entity
from gz.transport13 import Node

here = os.path.dirname(os.path.abspath(__file__))
GZ = os.path.join(here, "..", "gazebo")
STEP, WALL, VERB = 0.004, float(os.environ.get("WALL", 1500)), "VERB" in os.environ
R_W, LX, LY, V = 0.16, 0.34, 0.33, 0.45  # wheel radius, half wheelbase, half track [m], speed [m/s]


def rover(x, y, z, yaw, cameras):
    """Rigid body with two side beams.  One beam turns freely, so all four wheels stay on uneven ground."""
    box = (
        lambda n, m, p, s, c: f'<link name="{n}"><pose>{p}</pose><inertial><mass>{m}</mass><inertia><ixx>{m/12*(s[1]**2+s[2]**2):.4f}</ixx><iyy>{m/12*(s[0]**2+s[2]**2):.4f}</iyy><izz>{m/12*(s[0]**2+s[1]**2):.4f}</izz></inertia></inertial><collision name="c"><geometry><box><size>{s[0]} {s[1]} {s[2]}</size></box></geometry></collision><visual name="v"><geometry><box><size>{s[0]} {s[1]} {s[2]}</size></box></geometry><material><ambient>{c}</ambient><diffuse>{c}</diffuse></material></visual>'
    )
    cam = (
        lambda n, p, w, h, f: f'<sensor name="{n}" type="camera"><pose>{p}</pose><topic>{n}</topic><update_rate>1.25</update_rate><always_on>1</always_on><camera><horizontal_fov>{f}</horizontal_fov><image><width>{w}</width><height>{h}</height></image><clip><near>0.05</near><far>120</far></clip></camera></sensor>'
    )
    s = f'<model name="rover"><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>'
    s += (
        box("body", 36, "0 0 0.42 0 0 0", (0.72, 0.42, 0.20), "0.85 0.62 0.12 1")
        + '<visual name="mast"><pose>0.25 0 0.32 0 0 0</pose><geometry><box><size>0.05 0.05 0.45</size></box></geometry><material><ambient>0.7 0.7 0.7 1</ambient><diffuse>0.7 0.7 0.7 1</diffuse></material></visual><visual name="head"><pose>0.27 0 0.58 0 0 0</pose><geometry><box><size>0.08 0.24 0.09</size></box></geometry><material><ambient>0.2 0.2 0.2 1</ambient><diffuse>0.2 0.2 0.2 1</diffuse></material></visual>'
    )
    if cameras:
        s += cam("front", "0.33 0 0.58 0 0.30 0", 480, 270, 1.3) + cam(
            "chase", "-2.6 1.1 1.35 0 0.36 -0.34", 480, 270, 1.15
        )
    s += "</link>"
    for q, sy in (("l", 1), ("r", -1)):
        s += (
            box(f"beam_{q}", 3, f"0 {sy * 0.25} 0.36 0 0 0", (0.62, 0.04, 0.05), "0.45 0.45 0.45 1")
            + "</link>"
        )
        s += (
            f'<joint name="j_beam_{q}" type="{"revolute" if q == "l" else "fixed"}"><parent>body</parent><child>beam_{q}</child>'
            + (
                "<axis><xyz>0 1 0</xyz><limit><lower>-0.5</lower><upper>0.5</upper></limit><dynamics><damping>8</damping></dynamics></axis>"
                if q == "l"
                else ""
            )
            + "</joint>"
        )
        for e, sx in (("f", 1), ("b", -1)):
            m, w = 4.5, 0.12
            i1, i2 = m * (3 * R_W**2 + w**2) / 12, m * R_W**2 / 2
            geo = f"<geometry><cylinder><radius>{R_W}</radius><length>{w}</length></cylinder></geometry>"
            s += f'<link name="w{e}{q}"><pose>{sx * LX} {sy * LY} {R_W} -1.5708 0 0</pose><inertial><mass>{m}</mass><inertia><ixx>{i1:.4f}</ixx><iyy>{i1:.4f}</iyy><izz>{i2:.4f}</izz></inertia></inertial><collision name="c">{geo}<surface><friction><ode><mu>0.8</mu><mu2>0.5</mu2></ode></friction></surface></collision><visual name="v">{geo}<material><ambient>0.15 0.15 0.15 1</ambient><diffuse>0.15 0.15 0.15 1</diffuse></material></visual><visual name="bar"><geometry><box><size>{1.9 * R_W} 0.04 {w + 0.01}</size></box></geometry><material><ambient>0.6 0.6 0.6 1</ambient><diffuse>0.6 0.6 0.6 1</diffuse></material></visual></link>'
            s += f'<joint name="j_w{e}{q}" type="revolute"><parent>beam_{q}</parent><child>w{e}{q}</child><axis><xyz expressed_in="__model__">0 1 0</xyz></axis></joint>'
    s += f'<plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive"><left_joint>j_wfl</left_joint><left_joint>j_wbl</left_joint><right_joint>j_wfr</right_joint><right_joint>j_wbr</right_joint><wheel_separation>{2 * LY * 1.6:.3f}</wheel_separation><wheel_radius>{R_W}</wheel_radius><topic>cmd_vel</topic></plugin></model>'
    return s


def drive(route, height, frames=None, limit=400.0):
    P = np.array(route)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.arange(0, d[-1], 0.1)
    P = np.c_[np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])]
    yaw = np.arctan2(*(P[8] - P[0])[::-1])
    w = open(f"{GZ}/wietrznia.sdf").read()
    if not frames:  # rocks far from the route only cost time
        far = (
            lambda m: np.linalg.norm(P - [float(q) for q in m.group(1).split()[:2]], axis=1).min()
            > 3.0
        )
        w = re.sub(
            r'    <model name="rock_\d+"><static>true</static><pose>([^<]*)</pose>.*?</model>\n',
            lambda m: "" if far(m) else m.group(0),
            w,
        )
    w = w.replace(
        "<gravity>",
        f'<physics name="p" type="dart"><max_step_size>{STEP}</max_step_size><real_time_factor>0</real_time_factor></physics><gravity>',
        1,
    )
    w = w.replace("</world>", rover(*P[0], height + 0.25, yaw, bool(frames)) + "</world>")
    f = f"{GZ}/_rover_{os.getpid()}.sdf"
    open(f, "w").write(w)
    node, st = Node(), dict(m=None, k=0, log=[], n=0, img={}, out=None, best=(0.0, 0))
    pub = node.advertise("cmd_vel", Twist)
    if frames:
        os.makedirs(frames, exist_ok=True)

        def grab(name):
            def cb(q):
                t = q.header.stamp.sec + 1e-9 * q.header.stamp.nsec
                np.save(
                    f"{frames}/{name}_{t:08.2f}.npy",
                    np.frombuffer(q.data, np.uint8).reshape(q.height, q.width, 3),
                )

            return cb

        [node.subscribe(Image, c, grab(c)) for c in ("front", "chase")]
    fix = TestFixture(f)

    def pre(info, ecm):
        if st["m"] is None:
            st["m"] = Model(World(world_entity(ecm)).model_by_name(ecm, "rover"))
            st["b"] = st["m"].link_by_name(ecm, "body")
            Link(st["b"]).enable_velocity_checks(
                ecm, True
            )  # makes the physics system report the pose of the body

    def post(info, ecm):
        t = info.sim_time.total_seconds()
        if st["n"] % 12 == 0:  # about 20 Hz control on the pose of the body
            q = Link(st["b"]).world_pose(ecm)
            if q is None:
                return
            x = np.array([q.pos().x(), q.pos().y()])
            a = q.rot().yaw()
            k = st["k"] + int(np.argmin(np.linalg.norm(P[st["k"] : st["k"] + 25] - x, axis=1)))
            st["k"] = k
            g = P[min(k + 7, len(P) - 1)] - x
            e = (np.arctan2(g[1], g[0]) - a + np.pi) % (2 * np.pi) - np.pi
            m = Twist()
            if t > 2.0 and st["out"] is None:
                m.linear.x = V * max(0.0, np.cos(e)) ** 2
                m.angular.z = float(np.clip(1.8 * e, -0.9, 0.9))
            pub.publish(m)
            tilt = np.degrees(
                np.arccos(np.clip(np.cos(q.rot().roll()) * np.cos(q.rot().pitch()), -1, 1))
            )
            st["log"].append(
                [
                    t,
                    *x,
                    q.pos().z(),
                    q.rot().roll(),
                    q.rot().pitch(),
                    a,
                    float(np.linalg.norm(P[k] - x)),
                    k * 0.1,
                ]
            )
            if st["out"] is None:
                if k > st["best"][1]:
                    st["best"] = (t, k)
                if np.abs(x).max() > 31.9:
                    st["out"] = "left the site"
                elif tilt > 60:
                    st["out"] = "overturned"
                elif np.linalg.norm(P[-1] - x) < 0.6 or k >= len(P) - 3:
                    st["out"] = "goal"
                elif t - st["best"][0] > 25:
                    st["out"] = "stuck"
        st["n"] += 1

    fix.on_pre_update(pre)
    fix.on_post_update(post)
    fix.finalize()
    sv, t0 = fix.server(), time.time()
    while st["out"] is None and (not st["log"] or st["log"][-1][0] < limit):
        sv.run(True, 250, False)
        if VERB and st["log"]:
            print(np.round(st["log"][-1], 2).tolist(), round(time.time() - t0, 1), flush=True)
        if time.time() - t0 > WALL:
            break
    os.remove(f)
    L = np.array(st["log"])
    return dict(
        outcome=st["out"] or "too long",
        log=np.r_[L[::5], L[-1:]].round(3).tolist(),
        length=float(s[-1]),
        wall=time.time() - t0,
    )


if __name__ == "__main__":
    R = json.load(open(sys.argv[1]))
    fr, pick = (sys.argv[3], int(sys.argv[4])) if len(sys.argv) > 4 else (None, None)
    O = []
    for i, r in enumerate(R["routes"]):
        if (pick is not None and i != pick) or r["outcome"] != "goal":
            continue
        o = drive(r["path"], r["z0"], fr)
        L = np.array(o["log"])
        o["route"] = i
        O.append(o)
        w = o.pop("wall")
        print(
            i,
            o["outcome"],
            "planned",
            round(o["length"], 1),
            "m, done",
            round(L[-1, 8], 1),
            "m in",
            round(L[-1, 0]),
            "s; off the route, median",
            round(float(np.median(L[:, 7])), 2),
            "largest",
            round(float(L[:, 7].max()), 2),
            "m; tilt up to",
            round(float(np.degrees(np.abs(L[:, 4:6]).max()))),
            "deg; wall",
            round(w),
            "s",
            flush=True,
        )
        json.dump(O, open(sys.argv[2], "w"))
