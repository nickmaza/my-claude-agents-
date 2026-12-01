"""Turn the Meshy-generated temple arm into one that fits the frame sockets and the Pi tray.

    python meshy_arm.py meshy/meshy_arm_source.stl      -> stl/arm_meshy.stl (print 2)

  * scales the Meshy bar to the same section as glasses.py's arm (4 mm thick, 8 mm tall),
    with 107 mm from the front end to the start of the bend (12 mm tenon + 95 mm)
  * replaces the front tab with an exact 4 x 8 mm tenon and a 1.9 mm filament-pin hole
Needs: pip install trimesh manifold3d
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

import glasses as g

STRAIGHT = g.SOCKET_DEPTH + g.ARM_STRAIGHT     # front end -> start of the bend


def box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b


def load_meshy(path):
    """Meshy arm: length along x (front tab at +x), thickness y, height z (bend goes down)."""
    m = trimesh.load(path, force="mesh")
    v = m.vertices
    x_front, x_back = v[:, 0].max(), v[:, 0].min()
    length = x_front - x_back
    # straight-bar section, measured over the middle of the bar
    mid = v[(v[:, 0] < x_front - 0.15 * length) & (v[:, 0] > x_front - 0.6 * length)]
    z_lo, z_hi = np.percentile(mid[:, 2], [0.5, 99.5])
    y_lo, y_hi = np.percentile(mid[:, 1], [0.5, 99.5])
    # where the bar starts to bend: first slice (from the front) whose top drops below the bar
    xs = np.linspace(x_front - 0.5 * length, x_back, 200)
    bend = next(x for x in xs if v[np.abs(v[:, 0] - x) < length / 400][:, 2].max() < z_hi - 0.03 * (z_hi - z_lo))
    sx = STRAIGHT / (x_front - bend)
    sy = g.ARM_W / (y_hi - y_lo)
    sz = g.ARM_H / (z_hi - z_lo)
    # -> arm-local (glasses.py): X thickness, Y height, Z along the arm, socket mouth at Z = 0
    t = np.array([[0, -sy, 0, sy * (y_lo + y_hi) / 2],
                  [0, 0, sz, -sz * (z_lo + z_hi) / 2],
                  [-sx, 0, 0, sx * x_front - g.SOCKET_DEPTH],
                  [0, 0, 0, 1]], float)
    m.apply_transform(t)
    return m


def build(src):
    m = load_meshy(src)
    hw, hh = g.ARM_W / 2, g.ARM_H / 2
    m = trimesh.boolean.difference([m, box(-10, 10, -20, 20, -30, 2.0)], engine="manifold")
    tenon = box(-hw, hw, -hh, hh, -g.SOCKET_DEPTH, 2.5)
    m = trimesh.boolean.union([m, tenon], engine="manifold")
    pin = trimesh.creation.cylinder(radius=g.PIN_D / 2, height=10, sections=24)
    pin.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    pin.apply_translation((0, 0, -g.SOCKET_DEPTH / 2))
    return trimesh.boolean.difference([m, pin], engine="manifold")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "meshy" / "meshy_arm_source.stl"
    arm = build(src)
    p = arm.copy()                                             # on its side, like arm.stl
    p.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    lo, hi = p.bounds
    p.apply_translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    out = here / "stl" / "arm_meshy.stl"
    p.export(out)
    print(f"{out.name}: {p.extents.round(1)} mm, watertight={p.is_watertight}, "
          f"bodies={len(p.split(only_watertight=False))}")
