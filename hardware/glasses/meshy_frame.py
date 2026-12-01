"""Turn the Meshy-generated frame into a working camera-glasses frame.

    python meshy_frame.py meshy/meshy_source.stl      -> stl/frame_meshy.stl

Takes the Meshy model as-is (shape, nose pads, surface) and:
  * scales it to 140 mm wide and puts it in the same coordinates as glasses.py
    (X across, Y up, Z backward, front face at Z = 0)
  * replaces the small Meshy camera box with a pod that holds the Camera Module 3 Wide
    (same pocket, window and lid as glasses.py)
  * adds arm sockets + filament-pin holes at both corners for glasses.py's arms
Needs: pip install trimesh manifold3d
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh

import glasses as g

WIDTH = 140.0
ARM_Y = 34.0            # arm centre height (glasses.py arms, Pi tray, strap are unchanged)
CAM_Y0 = 31.0           # camera board bottom edge
FRONT_WALL = 2.0        # pod wall in front of the board; the lens pokes ~8 mm out past it
RECESS = 0.6            # shallow relief for parts on the front of the camera board


def box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b


def rot_y(deg):
    return trimesh.transformations.rotation_matrix(np.radians(deg), (0, 1, 0))


def socket_cutter(side, entry):
    """Arm socket + pin hole, matching glasses.py (splayed outward by SPLAY degrees)."""
    w, h = g.ARM_W + g.FIT, g.ARM_H + g.FIT
    c = box(-w / 2, w / 2, -h / 2, h / 2, -g.SOCKET_DEPTH, 2)
    pin = trimesh.creation.cylinder(radius=g.PIN_D / 2, height=30, sections=24)
    pin.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    pin.apply_translation((0, 0, -g.SOCKET_DEPTH / 2))
    c = trimesh.boolean.union([c, pin], engine="manifold")
    c.apply_transform(rot_y(side * g.SPLAY))
    c.apply_translation(entry)
    return c


def load_meshy(path):
    m = trimesh.load(path, force="mesh")
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    # Meshy: x across (wearer's left = +x), y depth (front = -y), z up.
    # -> ours: X across (wearer's right = +X), Y up, Z backward. Proper rotation, no mirroring.
    m.apply_transform(np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float))
    lo, hi = m.bounds
    m.apply_translation((-(lo[0] + hi[0]) / 2, -lo[1], 0))
    m.apply_scale(WIDTH / m.extents[0])
    rims = m.vertices[(np.abs(m.vertices[:, 0]) > 25) & (np.abs(m.vertices[:, 0]) < 55)]
    front = np.percentile(rims[:, 2], 1)                   # main front face (ignores the old pod)
    m.apply_translation((0, 0, -front))
    return m


def build(src):
    m = load_meshy(src)
    depth = float(np.percentile(m.vertices[(np.abs(m.vertices[:, 0]) > 25) & (np.abs(m.vertices[:, 0]) < 55)][:, 2], 98))  # frame depth
    union = trimesh.boolean.union
    diff = trimesh.boolean.difference

    # 1. remove the old camera box (it sticks out in front of and behind the frame)
    m = diff([m, box(-18, 18, CAM_Y0, 70, -15, 0), box(-18, 18, CAM_Y0, 70, depth, 30)], engine="manifold")

    # 2. new camera pod, flush with the frame front and back
    top = CAM_Y0 + g.CAM_H + 0.2
    pod = union([box(-17, 17, 39.0, top + 2.3, 0, depth),
                 box(-14.7, 14.7, CAM_Y0 - 2, 40.0, 0, depth)], engine="manifold")
    m = union([m, pod], engine="manifold")

    # 3. corner socket blocks (the Meshy corner blocks are too thin to hold an arm)
    entries = {}
    for s in (-1, 1):
        cx = s * 65.0
        m = union([m, box(cx - 5, cx + 5, ARM_Y - 8, ARM_Y + 8, 2, depth + 12)], engine="manifold")
        entries[s] = (cx, ARM_Y, depth + 12)

    # 4. cut camera pocket, front relief, lens window, arm sockets
    hx = g.CAM_W / 2 + 0.2
    cuts = [box(-hx, hx, CAM_Y0 - 0.2, top, FRONT_WALL, depth + 5),
            box(-10.5, 10.5, CAM_Y0 + 2, CAM_Y0 + g.CAM_H - 2, FRONT_WALL - RECESS, FRONT_WALL + 0.01)]
    wy = CAM_Y0 + g.CAM_H - 3 - g.LENS_WIN[1] / 2
    win = box(-g.LENS_WIN[0] / 2, g.LENS_WIN[0] / 2, wy - g.LENS_WIN[1] / 2, wy + g.LENS_WIN[1] / 2, -1, FRONT_WALL + 0.1)
    cuts.append(win)
    for s in (-1, 1):
        cuts.append(socket_cutter(s, entries[s]))
    m = diff([m] + cuts, engine="manifold")
    m.metadata.update(depth=depth, entries=entries)
    return m


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "meshy" / "meshy_source.stl"
    frame = build(src)
    out = here / "stl" / "frame_meshy.stl"
    printable = frame.copy()                                  # front face down, centred
    lo, hi = printable.bounds
    printable.apply_translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    printable.export(out)
    print(f"{out.name}: {printable.extents.round(1)} mm, watertight={printable.is_watertight}, "
          f"bodies={len(printable.split(only_watertight=False))}, depth={frame.metadata['depth']:.1f}")
