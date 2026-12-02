# Camera glasses

3D-printable glasses that record first-person video of your hands for footage2robot.
One size fits most adults: the arms splay outward and flex, an elastic strap through the
arm tips takes up any head size, and the nose rest comes in three widths.

![preview](preview.png)

## Parts to buy (about $90)

| Part | Notes | ~Price |
|---|---|---|
| Raspberry Pi Zero 2 W | | $15 |
| Raspberry Pi Camera Module 3 **Wide** | 25 × 24 mm board, 120° view | $35 |
| Pi Zero camera cable, 22-pin to 15-pin, **15 cm** | | $5 |
| 64 GB microSD, high-endurance | | $10 |
| Slim 5,000 mAh USB power bank | goes in a pocket | $15 |
| 1 m thin micro-USB cable, right-angle plug | | $6 |
| 6 × 6 mm tactile button, 4 × M2.5 × 6 mm screws, 2 short wires | start/stop recording | $4 |
| 10–12 mm elastic strap (or an eyewear retainer strap) | | $3 |

You also need a few cm of **1.75 mm filament**, which is used as hinge and nose pins.

## Print

Files are in `stl/`, already in print orientation. No supports are needed.
PETG is recommended (it won't warp in a hot car); PLA works. 0.2 mm layers, 3 walls, 20 % infill.

| File | Qty | Size (mm) |
|---|---|---|
| `frame.stl` | 1 | 140 × 64 × 20 |
| `arm.stl` | 2 | 144 × 28 × 4 |
| `pi_tray.stl` | 1 | 81 × 34 × 8 |
| `camera_lid.stl` | 1 | 25 × 24 × 5 |
| `nose_S.stl` / `nose_M.stl` / `nose_L.stl` | 1 | start with M |

The largest part is 144 mm long, so any printer with a bed of 150 mm or more works.
Printed parts weigh about 50 g in PETG.

## Assemble

1. **Camera.** Plug the cable into the camera. From behind the frame, press the camera into the
   pocket with the lens facing forward through the window. Thread the cable through the slot in
   `camera_lid`, then press the lid in with its rim against the board.
2. **Arms.** Push each arm's flat end into a socket on the back of the frame. Push a piece of
   1.75 mm filament through the small side hole to lock it, and trim it flush.
3. **Pi tray.** Screw the Pi onto the tray with its chips facing outward, the GPIO pins on top
   and the camera connector toward the front. Snap the tray onto the **left** arm.
4. **Camera cable.** Run it along the top of the frame to the left arm and plug it into the Pi.
   Tape it down or use a dab of glue.
5. **Button.** Press it into the square hole at the back of the tray and wire it to GPIO 3 and
   GND (pins 5 and 6).
6. **Nose rest.** Push two short pieces of filament into the holes under the bridge, then press
   the nose rest on. Swap in S or L if it sits too high or too low.
7. **Strap.** Thread the elastic through both arm tips and adjust it so the glasses are snug.

## Meshy frame (alternative front)

`stl/frame_meshy.stl` is the frame designed in Meshy, edited to work with the parts above.
Print it instead of `frame.stl`; everything else is the same, except that it has built-in nose pads,
so you don't need a `nose_*.stl`.

![meshy preview](preview_meshy.png)

What was changed from the Meshy model (`meshy/meshy_source.stl`):
- scaled to 140 mm wide
- the small camera box was replaced by a pod holding the Camera Module 3 Wide: a 25.4 × 24.4 mm
  pocket open at the back, a 2 mm front wall, and a 14 × 18 mm lens window
- arm sockets (4.25 × 8.25 mm, 12 mm deep, 7° outward) and filament-pin holes added to both
  corners, because the Meshy corner blocks were too thin to hold an arm

`stl/arm_meshy.stl` is the Meshy arm, scaled to the same 4 × 8 mm section as `arm.stl` with an
exact front tenon and pin hole, so it fits both frames and the Pi tray (print 2, on its side).
Its strap slot is only about 5 × 3 mm, too small for a flat elastic band, so use an eyewear
retainer strap with rubber end loops that slide over the arm tips. Redo with
`python meshy_arm.py path/to/arm.stl`.

`stl/pi_tray_meshy.stl` is the Meshy mounting plate scaled to 81 × 34 × 3 mm, with Meshy's holes
filled and exact ones drilled (M2.5 self-tap holes 58 × 23 mm apart, 6.4 mm button hole), plus the
snap-on rails. Print it rails up. Redo with `python meshy_tray.py path/to/plate.stl`.

Print the frame front face down (57 × 140 × 20 mm). The nose pads may need supports.
To redo the edits on a new Meshy export: `python meshy_frame.py path/to/model.stl`
(needs `pip install trimesh manifold3d`).

## Software

The recorder (button starts and stops clips) and the uploader that sends clips to footage2robot
are in [`pi/`](pi), with step-by-step setup.

## Change the design

All sizes are parameters at the top of `glasses.py` (frame width, arm length, splay, camera
position, clearances). Install CadQuery (`pip install cadquery`) and run:

```bash
python glasses.py          # writes stl/*.stl
python render_preview.py   # writes preview.png
```

If the arms are too tight or loose in their sockets, change `FIT` (default 0.25 mm).

## Not yet verified

- The camera and Pi sizes come from the published board dimensions, but the parts have not been
  test-fitted. Print `camera_lid` and the frame first and check the camera fits before printing
  the rest.
- The camera points straight ahead. Its 67° vertical view covers your hands when you look down
  at your work; a version tilted downward can be added if clips miss them.
