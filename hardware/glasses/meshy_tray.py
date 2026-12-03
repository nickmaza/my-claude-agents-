"""Turn the Meshy-generated mounting plate into the Pi Zero tray.

    python meshy_tray.py meshy/meshy_tray_source.stl      -> stl/pi_tray_meshy.stl

  * scales the Meshy plate to glasses.py's tray: 81 x 34 mm, 3 mm thick
  * fills Meshy's holes (they don't line up with the Pi) and drills exact ones:
    M2.5 self-tap holes 58 x 23 mm apart and a 6.4 mm square button hole
  * adds the snap-on rails that clip it to the LEFT arm (same as glasses.pi_tray)
Needs: pip install trimesh manifold3d shapely networkx
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

import glasses as g

G = g.TRAY_FIT                                  # clearance around the arm, per side
X_IN = -g.ARM_W / 2 - G                         # plate face that touches the arm
HY = g.PI_H / 2 + 2                             # half plate height (34 mm plate)
Z0, Z1 = g.TRAY_START, g.TRAY_START + g.TRAY_LEN


def box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b


def holes_in_section(m, height):
    """Centres and sizes of the holes in a horizontal slice of the raw Meshy plate."""
    loops = [np.asarray(d) for d in m.section(plane_origin=(0, 0, height), plane_normal=(0, 0, 1)).discrete]
    loops.sort(key=lambda a: -np.ptp(a[:, 0]) * np.ptp(a[:, 1]))
    return [(a[:, 0].mean(), a[:, 1].mean(), np.ptp(a[:, 0]), np.ptp(a[:, 1])) for a in loops[1:]]


def load_meshy(path):
    """Meshy plate: length x, height y, thickness z (counterbores on top)."""
    m = trimesh.load(path, force="mesh")
    lo, hi = m.bounds
    m.apply_translation(-(lo + hi) / 2 * np.array([1, 1, 0]))
    # widest outline of every hole through the thickness (the counterbores are wider at the top)
    holes = {}
    for h in np.linspace(0.1, 0.95, 9) * m.extents[2]:
        for cx, cy, w, d in holes_in_section(m, h):
            k = (round(cx / 20), round(cy / 20))
            pw, pd = holes.get(k, (0, 0, 0, 0))[2:]
            holes[k] = (cx, cy, max(w, pw), max(d, pd))
    sx, sy, sz = g.TRAY_LEN / m.extents[0], 2 * HY / m.extents[1], g.TRAY_T / m.extents[2]
    # -> arm-local, left arm: top (counterbore side) faces out (-X) where the Pi sits
    t = np.array([[0, 0, -sz, X_IN], [0, -sy, 0, 0], [-sx, 0, 0, (Z0 + Z1) / 2], [0, 0, 0, 1]], float)
    m.apply_transform(t)
    plugs = []
    for cx, cy, w, d in holes.values():
        z, y = (Z0 + Z1) / 2 - cx * sx, -cy * sy
        hw, hd = w * sx / 2 + 0.6, d * sy / 2 + 0.6
        plugs.append(box(X_IN - g.TRAY_T, X_IN, y - hd, y + hd, z - hw, z + hw))
    return m, plugs


def rails():
    hw, hh = g.ARM_W / 2, g.ARM_H / 2
    parts = []
    for zs in ((14, 26), (38, 50), (60, 72)):
        for sy in (-1, 1):
            y_a, y_b = sorted((sy * (hh + G), sy * (hh + G + 2)))
            parts.append(box(X_IN - 0.01, hw + G + 1.0, y_a, y_b, *zs))
            y_c, y_d = sorted((sy * (hh - 0.6), sy * (hh + G)))
            parts.append(box(hw + G, hw + G + 1.0, y_c, y_d, *zs))
    return parts


def build(src):
    m, plugs = load_meshy(src)
    m = trimesh.boolean.union([m] + plugs + rails(), engine="manifold")
    cuts = []
    pz0 = Z0 + 2 + (g.PI_L - g.PI_HOLES[0]) / 2
    for dz in (0, g.PI_HOLES[0]):
        for dy in (-g.PI_HOLES[1] / 2, g.PI_HOLES[1] / 2):
            c = trimesh.creation.cylinder(radius=1.1, height=g.TRAY_T + 2, sections=24)
            c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
            c.apply_translation((X_IN - g.TRAY_T / 2, dy, pz0 + dz))
            cuts.append(c)
    cuts.append(box(X_IN - g.TRAY_T - 1, X_IN + 1, 6, 6 + g.BUTTON, Z1 - 4 - g.BUTTON, Z1 - 4))
    return trimesh.boolean.difference([m] + cuts, engine="manifold")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "meshy" / "meshy_tray_source.stl"
    tray = build(src)
    p = tray.copy()                                 # Pi side down, rails up (like pi_tray.stl)
    p.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (0, 1, 0)))
    lo, hi = p.bounds
    p.apply_translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    out = here / "stl" / "pi_tray_meshy.stl"
    p.export(out)
    print(f"{out.name}: {p.extents.round(1)} mm, watertight={p.is_watertight}, "
          f"bodies={len(p.split(only_watertight=False))}")
