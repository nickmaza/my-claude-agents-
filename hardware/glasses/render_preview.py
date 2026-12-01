"""Render preview.png: the assembled glasses with the electronics placed and labelled."""
import math

import cadquery as cq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import glasses as g

PLASTIC, PCB, DARK = "#3a3f47", "#2f8f5b", "#15171a"
COLORS = {"frame": PLASTIC, "arm": PLASTIC, "pi_tray": "#5b6370", "camera_lid": "#5b6370",
          "nose": "#8a8f98", "camera": PCB, "lens": DARK, "pi": PCB, "button": DARK}


def to_world(local, side):
    """Arm-local point -> assembled coordinates (same transform as glasses.place_arm_local)."""
    a = math.radians(side * g.SPLAY)
    x, y, z = local
    ex, ey, ez = g.socket_entry(side)
    return (x * math.cos(a) + z * math.sin(a) + ex, y + ey, -x * math.sin(a) + z * math.cos(a) + ez)


def electronics():
    cam_top = g.CAM_Y0 + g.CAM_H
    lens_y = cam_top - 9.5
    cam = g.box(-g.CAM_W / 2, g.CAM_W / 2, g.CAM_Y0, cam_top, g.T, g.T + 1)
    lens = cq.Workplane("XY").workplane(offset=g.T).center(0, lens_y).circle(4.5).extrude(-10)
    x_out = -g.ARM_W / 2 - 0.15 - g.TRAY_T
    pi = g.place_arm_local(g.box(x_out - 1.4, x_out, -g.PI_H / 2, g.PI_H / 2, 8, 8 + g.PI_L), -1)
    z1 = g.TRAY_START + g.TRAY_LEN
    btn = g.place_arm_local(g.box(x_out - 3.5, x_out + 0.5, 6.2, 12.2, z1 - 10.2, z1 - 4.2), -1)
    return [("camera", cam), ("lens", lens), ("pi", pi), ("button", btn)], lens_y


def tris(shape):
    verts, faces = shape.val().tessellate(0.3, 0.3)
    v = np.array([(p.x, -p.z, p.y) for p in verts])        # plot axes: x, forward, up
    return v[np.array(faces)]


def P(p):
    return (p[0], -p[2], p[1])


parts = g.assembly()
extra, lens_y = electronics()
meshes = [(n, tris(s)) for n, s in parts + extra]

# cable paths
pi_conn = to_world((-6.5, 0, 9), -1)
ribbon = [(0, g.CAM_Y0 - 1, g.T + 6), (-15, 18, g.T + 1), (-58, 18, g.T + 1), (-60, 16, g.T + 16), pi_conn]
port = to_world((-6.5, -g.PI_H / 2, 62), -1)
power = [port, (port[0], port[1] - 25, port[2] + 5), (port[0] + 5, port[1] - 70, port[2] + 25)]
tips = [to_world((0, -16, g.ARM_STRAIGHT + 30), s) for s in (-1, 1)]
strap = [(tips[0][0] * math.cos(t) , tips[0][1], tips[0][2] + 95 * math.sin(t))
         for t in np.linspace(0, math.pi, 40)]

from mpl_toolkits.mplot3d import proj3d

FRONT = [
    ((0, lens_y, -10), "Camera Module 3 Wide\nlens looks out through the window", (0.30, 0.95)),
    ((0, -3, 0), "Nose rest (S / M / L)", (0.40, 0.06)),
    ((65, g.ARM_Y, g.T), "Arm socket\n+ filament pin", (0.02, 0.80)),
    ((-60, 18, 0), "Flat brow bar,\ndouble bridge", (0.78, 0.86)),
]
SIDE = [
    (to_world((-7, 8, 40), -1), "Raspberry Pi Zero 2 W\non snap-on tray", (0.38, 0.92)),
    (to_world((-9, 9, 80), -1), "Record button", (0.62, 0.80)),
    ((-60, 16, g.T + 16), "Camera ribbon cable", (0.02, 0.88)),
    (power[1], "Power cable to\npower bank in pocket", (0.50, 0.06)),
    (strap[14], "Elastic strap behind head\n(one size fits all)", (0.80, 0.30)),
    ((0, g.CAM_Y0 + 12, -2), "Camera pod", (0.02, 0.55)),
]
TOP = [
    ((0, g.CAM_Y0 + 12, g.T + 6), "Camera lid (press-fit\ninto back of pod)", (0.30, 0.03)),
    (ribbon[2], "Ribbon runs along\nback of brow bar", (0.74, 0.12)),
    (to_world((-7, 0, 40), -1), "Pi tray on\nLEFT arm", (0.80, 0.52)),
    (strap[26], "Strap", (0.78, 0.86)),
]

fig = plt.figure(figsize=(18, 6.6), dpi=140)
views = [(4, 90, "Front", FRONT, ((-80, 80), (-40, 40), (-45, 60))),
         (6, 180, "Left side", SIDE, ((-80, 80), (-230, 30), (-90, 70))),
         (88, 90, "Top (front at bottom)", TOP, ((-110, 110), (-230, 30), (-40, 60)))]
for i, (elev, azim, title, labels, lims) in enumerate(views):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    for n, t in meshes:
        ax.add_collection3d(Poly3DCollection(t, facecolors=COLORS[n], edgecolors=COLORS[n],
                                             linewidths=0.05, shade=True))
    for path, col, lw in ((ribbon, "#e07a1f", 3), (power, "#9aa0a6", 2), (strap, "#d1495b", 3)):
        q = np.array([P(p) for p in path])
        ax.plot(q[:, 0], q[:, 1], q[:, 2], color=col, lw=lw)
    (x0, x1), (y0, y1), (z0, z1) = lims
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0)); ax.view_init(elev, azim, vertical_axis="z")
    ax.set_axis_off(); ax.set_title(title, fontsize=12)
    fig.canvas.draw()
    for at, text, xyt in labels:
        a = P(at)
        x2, y2, _ = proj3d.proj_transform(a[0], a[1], a[2], ax.get_proj())
        ax.annotate(text, xy=(x2, y2), xycoords="data", xytext=xyt, textcoords="axes fraction",
                    fontsize=9, arrowprops=dict(arrowstyle="-", color="#555", lw=0.7),
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbb", lw=0.5))
fig.suptitle("footage2robot camera glasses: where everything goes", fontsize=14)
fig.tight_layout()
fig.savefig("preview.png", facecolor="white")
