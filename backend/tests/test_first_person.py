"""First-person (camera glasses) footage: hands placed from their own landmarks, head-camera frame."""

import copy
import json

import numpy as np
import pytest

from footage2robot import calibrate, egocentric
from footage2robot.extract import get_extractor
from footage2robot.extract.mediapipe_extractor import MediaPipeExtractor
from footage2robot.extract.synthetic import CAMERA_OFFSET
from footage2robot.pipeline import PipelineConfig, run_pipeline
from footage2robot.retarget import RetargetConfig, reference_frame
from footage2robot.retarget.hands import ee_position_cam
from footage2robot.schema import B, HumanMotion


@pytest.fixture(scope="module")
def raw():
    return get_extractor("synthetic").extract("")


def test_hands_are_placed_at_their_true_camera_position(raw):
    """No body needed: the hand's own landmarks + 2D outline give its position in the camera frame."""
    m = copy.deepcopy(raw)
    true_wrists = {s: raw.body_3d[:, B[f"{s}_wrist"]] + CAMERA_OFFSET for s in ("left", "right")}
    placed = egocentric.place_hands(m, calibrate.Camera(m.width, m.height))
    for s in ("left", "right"):
        got = m.body_3d[:, B[f"{s}_wrist"]]
        ok = np.isfinite(got[:, 0])
        assert ok.mean() > 0.9
        assert np.allclose(got[ok], true_wrists[s][ok], atol=0.01)
        side = 0 if s == "left" else 1
        true_centre = true_wrists[s] - raw.hands_3d[:, side, 0]       # hand landmarks are hand-centred
        assert placed[f"{s}_hand"]["median_distance_m"] == pytest.approx(np.nanmedian(true_centre[:, 2]), abs=0.01)
    assert np.isnan(m.body_3d[:, B["left_shoulder"]]).all()             # nothing invented for the body
    assert m.meta["frame"] == "camera"


def test_head_camera_frame_axes(raw):
    m = copy.deepcopy(raw)
    egocentric.place_hands(m, calibrate.Camera(m.width, m.height))
    R, origin, label = reference_frame(m, RetargetConfig())
    assert label == "camera" and np.allclose(origin, 0)
    # camera forward (+z) -> x, camera right (+x) -> -y (y is left), camera down (+y) -> -z
    assert np.allclose(R[0].T @ [0, 0, 1], [1, 0, 0]) and np.allclose(R[0].T @ [1, 0, 0], [0, -1, 0])
    assert np.allclose(R[0].T @ [0, 1, 0], [0, 0, -1])


def test_first_person_pipeline(tmp_path):
    cfg = PipelineConfig(extractor="synthetic", view="first_person", embodiments=["single_arm", "bimanual", "so101"],
                         formats=["json"], include_images=False, split="auto")
    summary = run_pipeline([""], tmp_path, cfg)
    clip = summary["clips"][0]
    assert clip["calibration"]["view"] == "first_person"
    by_emb = {d["embodiment"]: d for d in summary["datasets"]}
    assert all(by_emb[e]["exports"] for e in ("single_arm", "bimanual", "so101")), summary["warnings"]
    assert by_emb["single_arm"]["episodes"][0]["frame"].startswith("head camera")

    # single_arm positions are the hand's camera-frame position in head-camera axes
    motion = HumanMotion.load(tmp_path / "motion/episode_000.npz")
    side = 0 if by_emb["single_arm"]["episodes"][0]["hand"] == "left" else 1
    p = ee_position_cam(motion, side).astype(np.float64)
    want = np.stack([p[:, 2], -p[:, 0], -p[:, 1]], axis=1)
    ds = json.loads((tmp_path / "datasets/single_arm/json/dataset.json").read_text())
    ep = ds["episodes"][0]
    got = np.array(ep["state"])[:, :3]
    start = by_emb["single_arm"]["episodes"][0].get("trimmed_start", 0) + clip["segments"][0][0]
    assert np.allclose(got, want[start:start + len(got)], atol=1e-3)
    assert 0.5 < np.median(got[:, 0]) < 4.0                            # hands in front of the camera


def test_first_person_rejects_body_embodiments():
    for emb in ("humanoid", "keypoints", "unitree_g1"):
        with pytest.raises(ValueError, match="only the hands"):
            PipelineConfig(view="first_person", embodiments=[emb]).validate()
    with pytest.raises(ValueError, match="view"):
        PipelineConfig(view="sideways").validate()


def test_marker_followed_per_frame(tmp_path_factory):
    """A head-mounted camera moves, so the marker pose is solved in every frame."""
    import cv2
    cam = calibrate.Camera(640, 480)
    px, z = 100, 1.0
    size_m = px * z / cam.f
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, px)
    path = tmp_path_factory.mktemp("moving") / "moving.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    xs = np.linspace(150, 400, 30).astype(int)                         # the marker slides across the view
    for k, u in enumerate(xs):
        frame = np.full((480, 640), 255, np.uint8)
        if k not in (10, 11):                                          # hidden for two frames
            frame[190:190 + px, u:u + px] = marker
        w.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    w.release()
    track = calibrate.track_marker(str(path), size_m, cam, num_frames=30)
    assert track is not None and track["seen"] == pytest.approx(28 / 30)
    want_x = (xs + px / 2 - 320) * z / cam.f
    assert np.allclose(track["t"][:, 0], want_x, atol=0.02)            # follows the motion, gap interpolated
    assert np.allclose(track["t"][:, 2], z, atol=0.03)
    for R in track["R"]:
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)


def test_hands_only_side_assignment():
    """Without a body, two hands given the same label are split by image position."""
    ex = MediaPipeExtractor(hands_only=True)

    def det(x, label):
        pts = np.zeros((21, 2), np.float32)
        pts[:, 0] = x
        return {"2d": pts, "3d": np.zeros((21, 3)), "conf": 0.9, "label": label}

    left_img, right_img = det(0.2, "left"), det(0.8, "left")
    out = ex._assign_hands([right_img, left_img], None)
    assert out[0] is left_img and out[1] is right_img                 # first-person: left hand on image left
    third = MediaPipeExtractor()._assign_hands([right_img, left_img], None)
    assert third[0] is right_img                                      # facing the person: mirrored
    # distinct labels follow the (selfie-mirrored) label: "left" is the person's right hand
    out = ex._assign_hands([det(0.3, "right"), det(0.7, "left")], None)
    assert out[0]["label"] == "right" and out[1]["label"] == "left"
