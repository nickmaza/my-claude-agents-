"""Printable camera glasses for footage2robot (one size fits most adults).

Run:  python glasses.py            -> writes STL files to ./stl and a preview to ./preview.png

Coordinates (assembled): X across the face (+X = wearer's right), Y up, Z backward
toward the ears. The front face of the frame is the plane Z = 0. All sizes in mm.

Parts
  frame.stl         front frame with built-in camera pocket and two arm sockets (print 1)
  arm.stl           temple arm with strap slot; same part for both sides (print 2)
  pi_tray.stl       holds the Raspberry Pi Zero 2 W, snaps onto the left arm (print 1)
  camera_lid.stl    closes the camera pocket and holds the camera board (print 1)
  nose_S/M/L.stl    nose rests in three widths; print the one that fits (print 1)

Fit: arms splay outward and flex, a 10-12 mm elastic strap through the arm tips takes up
any head size, and the nose rest comes in three widths.
"""

from __future__ import annotations

import math
from pathlib import Path

import cadquery as cq

# ---- standard adult frame -----------------------------------------------------------
T = 6.0              # frame thickness
LENS_W, LENS_H, LENS_R = 50.0, 38.0, 9.0
BRIDGE = 20.0        # gap between lens openings
RIM = 5.0
LENS_CX = BRIDGE / 2 + LENS_W / 2          # 35 -> total front width 140
END_X0, END_X1 = 60.0, 70.0                # endpiece (arm socket) span

# ---- arms ---------------------------------------------------------------------------
ARM_W, ARM_H = 4.0, 8.0                    # thickness (X) x height (Y)
ARM_Y = 8.0                                # arm centre height on the frame
SPLAY = 7.0                                # degrees outward per side
SOCKET_DEPTH = 12.0                        # tenon length inside the frame socket
SOCKET_BLOCK = 14.0                        # how far the socket block sticks out behind the frame
FIT = 0.25                                 # sliding clearance (total)
PIN_D = 2.1                                # hole for a 1.75 mm filament pin (printed holes come out small)
TRAY_FIT = 0.4                             # gap between the Pi tray's clips and the arm, per side
ARM_STRAIGHT = 95.0                        # hinge to ear bend
EAR_LEN, EAR_ANGLE = 30.0, 25.0            # bend down behind the ear
STRAP_SLOT = (2.8, 11.0)                   # for a 10-12 mm elastic strap

# ---- camera: Raspberry Pi Camera Module 3 (Wide) board 25 x 24 x 1 ------------------
CAM_W, CAM_H = 25.0, 24.0
CAM_Y0 = 17.5                              # board bottom edge height
CAM_BACK_SPACE = 3.0                       # room for parts on the back of the board
CAM_LID_T = 1.6
LENS_WIN = (14.0, 18.0)                    # through-hole for the lens (generous)

# ---- Raspberry Pi Zero 2 W: 65 x 30, M2.5 holes 58 x 23 -----------------------------
PI_L, PI_H = 65.0, 30.0
PI_HOLES = (58.0, 23.0)
TRAY_T = 3.0
TRAY_START = 6.0                           # distance from the socket to the tray front
TRAY_LEN = 81.0
BUTTON = 6.4                               # 6 x 6 mm tactile switch


def box(x0, x1, y0, y1, z0, z1):
    return (cq.Workplane("XY")
            .box(x1 - x0, y1 - y0, z1 - z0, centered=False)
            .translate((x0, y0, z0)))


def rrect(cx, cy, w, h, r, z0, z1):
    s = (cq.Workplane("XY").workplane(offset=z0).center(cx, cy)
         .rect(w, h).extrude(z1 - z0))
    return s.edges("|Z").fillet(min(r, w / 2 - 0.01, h / 2 - 0.01))


def prism(points, z0, z1):
    return cq.Workplane("XY").workplane(offset=z0).polyline(points).close().extrude(z1 - z0)


def socket_entry(side):
    return (side * (END_X0 + END_X1) / 2, ARM_Y, T + SOCKET_BLOCK)


def place_arm_local(shape, side):
    """Arm-local coordinates (entry at origin, arm along +Z) -> assembled position."""
    return shape.rotate((0, 0, 0), (0, 1, 0), side * SPLAY).translate(socket_entry(side))


# ---------------------------------------------------------------------------------------
def frame():
    depth = (-1, T + 1)
    nose = [(-8, 8), (8, 8), (15, -30), (-15, -30)]
    nose_band = [(-12.5, 12), (12.5, 12), (19.5, -30), (-19.5, -30)]

    body = rrect(-LENS_CX, 0, LENS_W + 2 * RIM, LENS_H + 2 * RIM, LENS_R + RIM, 0, T)
    body = body.union(rrect(LENS_CX, 0, LENS_W + 2 * RIM, LENS_H + 2 * RIM, LENS_R + RIM, 0, T))
    body = body.union(box(-END_X1, END_X1, 12, 24, 0, T))                # flat brow bar
    body = body.union(box(-12, 12, 8, 24, 0, T))                         # bridge
    body = body.union(rrect(0, CAM_Y0 + CAM_H / 2, 34, 32, 5, 0, T))      # camera pod on top
    for s in (-1, 1):                                                    # chunky corner blocks
        body = body.union(rrect(s * (END_X0 + END_X1) / 2, 10, END_X1 - END_X0, 28, 2, 0, T))

    for s in (-1, 1):
        opening = rrect(s * LENS_CX, 0, LENS_W, LENS_H, LENS_R, *depth)
        opening = opening.cut(prism(nose_band, *depth))
        body = body.cut(opening)
    body = body.cut(prism(nose, *depth))
    body = body.cut(prism([(-5, 11.5), (5, 11.5), (7, 15), (-7, 15)], *depth))  # double bridge

    # camera pocket behind the brow: board rests on the frame's back face, lens pokes through
    hx = CAM_W / 2 + 0.2
    pocket_d = 1.0 + CAM_BACK_SPACE + CAM_LID_T
    cy0, cy1 = CAM_Y0 - 0.2, CAM_Y0 + CAM_H + 0.2
    body = body.union(box(-hx - 2.8, hx + 2.8, cy0 - 2, cy1 + 2, T, T + pocket_d))
    body = body.cut(box(-hx, hx, cy0, cy1, T, T + pocket_d + 1))
    body = body.cut(box(-10.5, 10.5, CAM_Y0 + 2, CAM_Y0 + CAM_H - 2, T - 1.2, T + 0.01))
    top = CAM_Y0 + CAM_H
    body = body.cut(rrect(0, top - 3 - LENS_WIN[1] / 2, LENS_WIN[0], LENS_WIN[1], 3, *depth))

    # arm sockets + filament pins
    for s in (-1, 1):
        cx = s * (END_X0 + END_X1) / 2
        body = body.union(box(cx - 5, cx + 5, ARM_Y - 8, ARM_Y + 8, T, T + SOCKET_BLOCK))
        cutter = box(-(ARM_W + FIT) / 2, (ARM_W + FIT) / 2, -(ARM_H + FIT) / 2, (ARM_H + FIT) / 2,
                     -SOCKET_DEPTH, 2)
        pin = (cq.Workplane("YZ").circle(PIN_D / 2).extrude(30).translate((-15, 0, -SOCKET_DEPTH / 2)))
        body = body.cut(place_arm_local(cutter.union(pin), s))

    # filament-pin holes for the nose rest (bridge bar underside)
    for x in (-4, 4):
        body = body.cut(cq.Workplane("XZ").center(x, T / 2).circle(PIN_D / 2).extrude(-6)
                        .translate((0, 8, 0)))
    return body


def arm():
    """Arm-local: entry at origin, arm along +Z, centred on X and Y."""
    hw, hh = ARM_W / 2, ARM_H / 2
    a = box(-hw, hw, -hh, hh, -SOCKET_DEPTH, ARM_STRAIGHT)
    a = a.cut(cq.Workplane("YZ").circle(PIN_D / 2).extrude(10).translate((-5, 0, -SOCKET_DEPTH / 2)))
    ear = box(-hw, hw, -hh, hh, 0, EAR_LEN)
    tip = box(-hw, hw, -STRAP_SLOT[1] / 2 - 2.5, hh, EAR_LEN, EAR_LEN + 9)
    tip = tip.cut(box(-5, 5, -STRAP_SLOT[1] / 2, STRAP_SLOT[1] / 2 - 2.5,
                      EAR_LEN + 3, EAR_LEN + 3 + STRAP_SLOT[0]))
    ear = ear.union(tip)
    ear = ear.rotate((0, 0, 0), (1, 0, 0), EAR_ANGLE).translate((0, 0, ARM_STRAIGHT))
    joint = cq.Workplane("YZ").circle(hh).extrude(ARM_W).translate((-hw, 0, ARM_STRAIGHT))
    return a.union(ear).union(joint)


def pi_tray():
    """Arm-local, for the LEFT arm: plate on the outer (-X) side, clips around the arm."""
    hw, hh, g = ARM_W / 2, ARM_H / 2, TRAY_FIT
    x_in = -hw - g
    z0, z1 = TRAY_START, TRAY_START + TRAY_LEN
    hy = PI_H / 2 + 2
    t = box(x_in - TRAY_T, x_in, -hy, hy, z0, z1).edges("|X").fillet(3)
    for zs in ((14, 26), (38, 50), (60, 72)):
        for sy in (-1, 1):
            y_a, y_b = sorted((sy * (hh + g), sy * (hh + g + 2)))
            t = t.union(box(x_in, hw + g + 1.0, y_a, y_b, *zs))             # rail
            y_c, y_d = sorted((sy * (hh - 0.6), sy * (hh + g)))
            t = t.union(box(hw + g, hw + g + 1.0, y_c, y_d, *zs))           # snap lip
    pz0 = z0 + 2
    for dz in (0, PI_HOLES[0]):
        for dy in (-PI_HOLES[1] / 2, PI_HOLES[1] / 2):
            hole = (cq.Workplane("YZ").circle(1.1).extrude(TRAY_T + 2)
                    .translate((x_in - TRAY_T - 1, dy, pz0 + (PI_L - PI_HOLES[0]) / 2 + dz)))
            t = t.cut(hole)
    t = t.cut(box(x_in - TRAY_T - 1, x_in + 1, 6, 6 + BUTTON, z1 - 4 - BUTTON, z1 - 4))
    return t


def camera_lid():
    w, h = CAM_W + 0.4 - 0.3, CAM_H + 0.4 - 0.3
    lid = box(-w / 2, w / 2, 0, h, 0, CAM_LID_T)
    rim = box(-w / 2, w / 2, 0, h, CAM_LID_T, CAM_LID_T + CAM_BACK_SPACE)
    rim = rim.cut(box(-w / 2 + 1.5, w / 2 - 1.5, -1, h - 1.5, 0, 20))       # open at the bottom
    lid = lid.union(rim)
    return lid.cut(box(-9, 9, 1.0, 3.5, -1, 5))                              # ribbon slot


def nose_rest(top_width):
    """Assembled coordinates: hangs under the bridge bar, pads sit just behind the frame."""
    spread = 12 * math.tan(math.radians(30))
    hb = top_width / 2 + spread + 3
    n = box(-7.5, 7.5, 2, 8, 0, T)
    n = n.union(box(-hb, hb, -8, 8, T + 0.5, T + 10))
    n = n.union(box(-7.5, 7.5, 2, 8, T, T + 0.5))
    notch = [(-top_width / 2, 4), (top_width / 2, 4), (top_width / 2 + spread, -8.01),
             (-top_width / 2 - spread, -8.01)]
    n = n.cut(prism(notch, -1, T + 11))
    for x in (-4, 4):
        n = n.cut(cq.Workplane("XZ").center(x, T / 2).circle(PIN_D / 2).extrude(3.5)
                  .translate((0, 8, 0)))
    return n


NOSE_SIZES = {"S": 12.0, "M": 15.0, "L": 18.0}


# ---- print orientation ---------------------------------------------------------------
def on_bed(shape):
    bb = shape.val().BoundingBox()
    return shape.translate((-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin))


def export(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    parts = {
        "frame": frame(),                                                    # front face down
        "arm": arm().rotate((0, 0, 0), (0, 1, 0), 90),                       # on its side
        "pi_tray": pi_tray().rotate((0, 0, 0), (0, 1, 0), -90),              # Pi side down
        "camera_lid": camera_lid(),
    }
    for k, w in NOSE_SIZES.items():
        parts[f"nose_{k}"] = nose_rest(w).rotate((0, 0, 0), (1, 0, 0), 180)  # pads up
    sizes = {}
    for name, shape in parts.items():
        shape = on_bed(shape)
        cq.exporters.export(shape, str(out / f"{name}.stl"), tolerance=0.05, angularTolerance=0.1)
        bb = shape.val().BoundingBox()
        sizes[name] = (bb.xlen, bb.ylen, bb.zlen)
    return sizes


def assembly():
    parts = [("frame", frame())]
    for s in (-1, 1):
        parts.append(("arm", place_arm_local(arm(), s)))
    parts.append(("pi_tray", place_arm_local(pi_tray(), -1)))
    lid = camera_lid().rotate((0, 0, 0), (0, 1, 0), 180).translate(
        (0, CAM_Y0 - 0.05, T + 1.0 + CAM_BACK_SPACE + CAM_LID_T))
    parts.append(("camera_lid", lid))
    parts.append(("nose", nose_rest(NOSE_SIZES["M"])))
    return parts


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for name, (x, y, z) in export(here / "stl").items():
        print(f"{name:12s} {x:6.1f} x {y:6.1f} x {z:6.1f} mm")
