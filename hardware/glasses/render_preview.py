"""Render preview.png of the assembled glasses (needs matplotlib)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import glasses as g

COLORS = {"frame": "#3a3f47", "arm": "#3a3f47", "pi_tray": "#2e7d6b", "camera_lid": "#c0662b", "nose": "#8a8f98"}


def tris(shape):
    verts, faces = shape.val().tessellate(0.3, 0.3)
    v = np.array([(p.x, -p.z, p.y) for p in verts])        # plot axes: x, back, up
    return v[np.array(faces)]


fig = plt.figure(figsize=(12, 5.2), dpi=150)
views = [(18, -62, "Front three-quarter"), (12, 200, "Rear (camera pocket + Pi tray)"), (0, -90, "Front")]
parts = g.assembly()
meshes = [(n, tris(p)) for n, p in parts]
for i, (elev, azim, title) in enumerate(views):
    ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    for n, t in meshes:
        ax.add_collection3d(Poly3DCollection(t, facecolors=COLORS[n], edgecolors=COLORS[n], linewidths=0.05, shade=True))
    ax.set_xlim(-75, 75); ax.set_ylim(-140, 10); ax.set_zlim(-75, 75)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev, azim); ax.set_axis_off(); ax.set_title(title, fontsize=10)
fig.tight_layout()
fig.savefig("preview.png", facecolor="white")
