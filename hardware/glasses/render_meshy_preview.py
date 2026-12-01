"""Render preview_meshy.png: the edited Meshy frame with arms, camera, lid and Pi tray installed."""
import cadquery as cq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import glasses as g
import meshy_frame as mf

frame = mf.build("meshy/meshy_source.stl")
ENTRIES = frame.metadata["entries"]
frame = frame.simplify_quadric_decimation(face_count=40000)


def cq_mesh(shape):
    v, f = shape.val().tessellate(0.3, 0.3)
    return trimesh.Trimesh([(p.x, p.y, p.z) for p in v], f)


def place(shape, s):
    return shape.rotate((0, 0, 0), (0, 1, 0), s * g.SPLAY).translate(ENTRIES[s])


x_out = -g.ARM_W / 2 - 0.15 - g.TRAY_T
items = [(frame, "#3a3f47")]
items += [(cq_mesh(place(g.arm(), s)), "#3a3f47") for s in (-1, 1)]
items.append((cq_mesh(place(g.pi_tray(), -1)), "#5b6370"))
items.append((cq_mesh(place(g.box(x_out - 1.4, x_out, -15, 15, 8, 73), -1)), "#2f8f5b"))
lid = g.camera_lid().rotate((0, 0, 0), (0, 1, 0), 180).translate(
    (0, mf.CAM_Y0 - 0.05, mf.FRONT_WALL + 1 + g.CAM_BACK_SPACE + g.CAM_LID_T))
items.append((cq_mesh(lid), "#c0662b"))
lens = trimesh.creation.cylinder(radius=4.5, height=10)
lens.apply_translation((0, mf.CAM_Y0 + 24 - 9.5, mf.FRONT_WALL - 5))
items.append((lens, "#15171a"))

fig = plt.figure(figsize=(15, 5.5), dpi=140)
for i, (e, a, t) in enumerate([(10, 90, "Front"), (18, 125, "Front, from the wearer's left"),
                               (20, 240, "Back: camera lid (orange) and Pi tray")]):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    for m, c in items:
        v = m.vertices[:, [0, 2, 1]] * np.array([1, -1, 1])
        ax.add_collection3d(Poly3DCollection(v[m.faces], facecolors=c, edgecolors=c, linewidths=0.03, shade=True))
    ax.set_xlim(-80, 80); ax.set_ylim(-150, 10); ax.set_zlim(-40, 80)
    ax.set_box_aspect((160, 160, 120)); ax.view_init(e, a); ax.set_axis_off(); ax.set_title(t)
fig.suptitle("Your Meshy frame, edited to hold the camera and arms", fontsize=13)
fig.tight_layout(); fig.savefig("preview_meshy.png", facecolor="white")
