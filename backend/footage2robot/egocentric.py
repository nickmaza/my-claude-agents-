"""First-person (head-mounted camera) footage: hands only, no body in view.

Third-person footage hangs everything off the tracked body: hands are placed at the
body model's wrists and poses are expressed relative to the torso. From a pair of
camera glasses only the hands are visible, so here:

* each hand is placed in 3D from its own landmarks: the hand tracker's metric,
  camera-aligned hand shape plus its 2D outline give the hand's distance from the
  camera (see ``calibrate.hand_translation``);
* the body model's wrist / index / pinky / thumb points are filled from the hand,
  so every downstream step (gripper, orientation, episode splitting, robots) runs
  unchanged;
* the reference frame is the head camera (x forward, y left, z up) — or, with the
  printed workspace marker, the marker, tracked per frame because the head moves.
"""

from __future__ import annotations

import numpy as np

from .calibrate import Camera, hand_translation
from .schema import B, H, SIDES, HumanMotion

# Robot-style axes (x forward, y left, z up) expressed in camera coordinates
# (x image-right, y image-down, z forward), as columns.
CAMERA_R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], np.float32)

# Embodiments that need the body (torso, legs, head) and so cannot come from first-person footage.
BODY_ONLY = {"humanoid", "keypoints"}

# body landmark <- hand landmark, for the points the hand-level features read from the body
_BODY_FROM_HAND = {"wrist": "wrist", "index": "index_mcp", "pinky": "pinky_mcp", "thumb": "thumb_tip"}

# Camera Module 3 Wide: 102 degrees across the long side of the image
GLASSES_FOV_DEG = 102.0


def place_hands(motion: HumanMotion, cam: Camera) -> dict:
    """Put both hands into the camera frame and use the head camera as the reference frame.

    Modifies ``motion`` in place (call it on the raw tracking, before cleaning, so the
    placed points are gap-filled and smoothed with everything else). Returns a summary.
    """
    motion.body_3d[:] = np.nan
    motion.body_2d[:] = np.nan
    motion.body_conf[:] = 0
    placed = {}
    for side, name in enumerate(SIDES):
        t = hand_translation(motion, cam, side)
        ok = np.isfinite(t[:, 0])
        for body_pt, hand_pt in _BODY_FROM_HAND.items():
            j = B[f"{name}_{body_pt}"]
            motion.body_3d[ok, j] = motion.hands_3d[ok, side, H[hand_pt]] + t[ok]
            motion.body_2d[ok, j] = motion.hands_2d[ok, side, H[hand_pt]]
            motion.body_conf[ok, j] = motion.hands_conf[ok, side]
        depth = t[ok, 2]
        placed[f"{name}_hand"] = {"frames": int(ok.sum()),
                                  "median_distance_m": round(float(np.median(depth)), 3) if ok.any() else None}
    motion.world_R = CAMERA_R.copy()
    motion.world_origin = np.zeros((motion.num_frames, 3), np.float32)
    motion.meta.update(view="first_person", frame="camera", fov_deg=cam.fov_deg)
    return placed


def use_marker_frame(motion: HumanMotion, marker: dict) -> None:
    """Express poses relative to the workspace marker, tracked per frame (the head moves)."""
    motion.world_R = np.asarray(marker["R"], np.float32)
    motion.world_origin = np.asarray(marker["t"], np.float32)
    motion.meta["frame"] = "marker"


def check_embodiments(embodiments: list[str]) -> None:
    from .robots import ROBOTS

    bad = [e for e in embodiments if e in BODY_ONLY or (e in ROBOTS and ROBOTS[e].kind == "humanoid")]
    if bad:
        raise ValueError(f"First-person footage shows only the hands, so it cannot drive {', '.join(bad)}. "
                         "Use single_arm, bimanual, dex_hand or a robot arm.")
