"""Tests for the glasses recorder and uploader that run off the Pi.

A stand-in camera script plays the part of rpicam-vid (writes until SIGINT, then
finishes the file), and the uploader talks to a real footage2robot server.
    pytest hardware/glasses/pi/test_pi.py
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import recorder as rec  # noqa: E402
import upload as up  # noqa: E402

FAKE_CAMERA = r'''
import signal, sys, time
out = sys.argv[sys.argv.index("-o") + 1]
if "--fail" in sys.argv:
    print("ERROR: no cameras available", file=sys.stderr)
    sys.exit(1)
stop = []
signal.signal(signal.SIGINT, lambda *a: stop.append(1))
with open(out, "wb") as f:
    while not stop:
        f.write(b"frame"); f.flush(); print("#1 (30.00 fps)", flush=True); time.sleep(0.01)
    f.write(b"moov")                      # finished cleanly
'''


@pytest.fixture
def settings(tmp_path, monkeypatch):
    cam = tmp_path / "fake_camera.py"
    cam.write_text(FAKE_CAMERA)
    monkeypatch.setenv("CLIPS_DIR", str(tmp_path / "clips"))
    monkeypatch.setenv("CAMERA_CMD", f"{sys.executable} {cam}")
    monkeypatch.setenv("MIN_FREE_MB", "1")
    return rec.Settings()


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_press_twice_saves_a_finished_clip(settings):
    r = rec.Recorder(settings, rec.Led(base=Path("/nonexistent")))
    r.toggle()
    assert r.recording and r.part and r.part.name.endswith(".mp4.part")
    assert wait_for(lambda: r.part.exists() and r.part.stat().st_size > 50)
    assert not list(settings.clips_dir.glob("*.mp4"))         # never a half-written .mp4
    r.toggle()
    assert not r.recording
    [clip] = settings.clips_dir.glob("clip_*.mp4")
    assert clip.read_bytes().endswith(b"moov")                # camera was allowed to finish the file
    assert r.led.history == ["on", "blink2"]


def test_camera_failure_is_reported(settings):
    settings.camera_cmd += " --fail"
    r = rec.Recorder(settings, rec.Led(base=Path("/nonexistent")))
    r.toggle()
    assert wait_for(lambda: not r.recording)
    assert r.led.history[-1] == "blink5"
    assert not list(settings.clips_dir.glob("clip_*"))


def test_refuses_to_record_when_card_is_full(settings, monkeypatch):
    r = rec.Recorder(settings, rec.Led(base=Path("/nonexistent")))
    monkeypatch.setattr(r, "free_mb", lambda: 10.0)
    settings.min_free_mb = 500
    assert r.start() is False and not r.recording and r.led.history == ["blink5"]


def test_time_limit_stops_the_clip(settings):
    settings.max_clip_s = 0.3
    r = rec.Recorder(settings, rec.Led(base=Path("/nonexistent")))
    r.start()
    assert wait_for(lambda: not r.recording and r.saved)


def test_default_camera_command():
    s = rec.Settings()
    cmd = s.camera_command()
    assert cmd[cmd.index("--width") + 1] == "1920" and "--codec" in cmd and "-t" in cmd


def test_led_writes_sysfs(tmp_path):
    (tmp_path / "trigger").write_text("mmc0")
    (tmp_path / "brightness").write_text("0")
    led = rec.Led(base=tmp_path)
    assert (tmp_path / "trigger").read_text() == "none"
    led.on()
    assert (tmp_path / "brightness").read_text() == "1"
    led.off()
    assert (tmp_path / "brightness").read_text() == "0"


def test_multipart_size_matches_body(tmp_path):
    a, b = tmp_path / "clip_1.mp4", tmp_path / "clip_2.mp4"
    a.write_bytes(os.urandom(3000))
    b.write_bytes(os.urandom(1234567))
    size, body = up.multipart({"config": "{}"}, [a, b], "xyz")
    assert size == sum(len(c) for c in body())


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """A real footage2robot server without accounts."""
    pytest.importorskip("footage2robot")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "FOOTAGE2ROBOT_DATA_DIR": str(tmp_path_factory.mktemp("data")),
           "FOOTAGE2ROBOT_FIREBASE_PROJECT": "", "FOOTAGE2ROBOT_FIREBASE_WEB_CONFIG": ""}
    proc = subprocess.Popen([sys.executable, "-m", "footage2robot.cli", "serve", "--port", str(port),
                             "--workers", "1"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"

    def up_():
        try:
            return urllib.request.urlopen(f"{url}/api/health", timeout=1).status == 200
        except OSError:
            return False
    assert wait_for(up_, 60)
    yield url
    proc.terminate()
    proc.wait()


def _clip(path: Path) -> None:
    import cv2
    import numpy as np
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(10):
        w.write(np.full((240, 320, 3), 100, np.uint8))
    w.release()


def test_upload_creates_a_first_person_job(server, tmp_path, monkeypatch):
    clips = tmp_path / "clips"
    clips.mkdir()
    for n in ("clip_20261202_100000.mp4", "clip_20261202_100100.mp4"):
        _clip(clips / n)
    (clips / "clip_20261202_100200.mp4.part").write_bytes(b"still recording")
    monkeypatch.setattr(up, "load_settings", lambda *a: None)
    assert up.main(["--server", server, "--clips-dir", str(clips), "--task", "stack the cups"]) == 0
    assert sorted(p.name for p in (clips / "uploaded").iterdir()) == ["clip_20261202_100000.mp4",
                                                                     "clip_20261202_100100.mp4"]
    assert (clips / "clip_20261202_100200.mp4.part").exists()  # unfinished clip left alone
    jobs = json.loads(urllib.request.urlopen(f"{server}/api/jobs").read())
    assert len(jobs) == 1
    job = jobs[0]

    def finished():
        nonlocal job
        job = json.loads(urllib.request.urlopen(f"{server}/api/jobs/{jobs[0]['id']}").read())
        return job["status"] in ("done", "failed")
    assert wait_for(finished, 120)
    cfg = job["summary"]["config"]
    assert cfg["view"] == "first_person" and cfg["task"] == "stack the cups" and cfg["fov_deg"] == 102.0
    assert len(job["summary"]["clips"]) == 2
    assert up.main(["--server", server, "--clips-dir", str(clips)]) == 0       # nothing new to send


def test_upload_reports_unreachable_server(tmp_path, monkeypatch, capsys):
    (tmp_path / "clip_1.mp4").write_bytes(b"x")
    monkeypatch.setattr(up, "load_settings", lambda *a: None)
    assert up.main(["--server", "http://127.0.0.1:9", "--clips-dir", str(tmp_path)]) == 1
    assert "Could not reach" in capsys.readouterr().err
    assert (tmp_path / "clip_1.mp4").exists()                  # kept for the next try
