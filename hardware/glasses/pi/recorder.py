#!/usr/bin/env python3
"""Camera-glasses recorder for the Raspberry Pi Zero 2 W.

Press the button to start a clip, press again to stop. Hold it for 3 seconds to shut
the Pi down safely (pressing it again later turns the Pi back on: the button is on
GPIO 3, which wakes a halted Pi).

The Pi's green activity light shows what is happening:
    on            recording
    2 quick blinks clip saved
    5 fast blinks something went wrong (camera missing, card full)

Clips are saved as  CLIPS_DIR/clip_YYYYmmdd_HHMMSS.mp4  (written as .part until finished,
so a clip that is still recording is never uploaded). Settings come from environment
variables, normally set in /etc/default/glasses-recorder.
"""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger("glasses")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


class Settings:
    def __init__(self) -> None:
        self.clips_dir = Path(_env("CLIPS_DIR", str(Path.home() / "clips")))
        self.width = int(_env("WIDTH", "1920"))
        self.height = int(_env("HEIGHT", "1080"))
        self.fps = int(_env("FPS", "30"))
        self.bitrate = _env("BITRATE", "8000000")             # bits/s: ~60 MB per minute at 1080p
        self.rotation = int(_env("ROTATION", "0"))             # 180 if the picture comes out upside down
        self.button_gpio = int(_env("BUTTON_GPIO", "3"))
        self.hold_s = float(_env("HOLD_S", "3"))
        self.max_clip_s = float(_env("MAX_CLIP_S", "600"))     # safety stop after 10 minutes
        self.min_free_mb = float(_env("MIN_FREE_MB", "500"))
        self.camera_cmd = _env("CAMERA_CMD", "")               # override the whole camera command (tests)

    def camera_command(self) -> list[str]:
        if self.camera_cmd:
            return shlex.split(self.camera_cmd)
        exe = shutil.which("rpicam-vid") or shutil.which("libcamera-vid") or "rpicam-vid"
        return [exe, "-t", "0", "-n", "--width", str(self.width), "--height", str(self.height),
                "--framerate", str(self.fps), "--bitrate", self.bitrate, "--rotation", str(self.rotation),
                "--autofocus-mode", "continuous", "--codec", "libav", "--libav-format", "mp4"]


class Led:
    """The Pi's green activity light (no-op where it can't be controlled, e.g. not running as root)."""

    def __init__(self, base: Path | None = None):
        candidates = [base] if base else [Path("/sys/class/leds/ACT"), Path("/sys/class/leds/led0")]
        self.path = next((p for p in candidates if p and p.exists()), None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.history: list[str] = []                           # what was shown, for tests
        if self.path:
            self._write("trigger", "none")

    def _write(self, name: str, value: str) -> None:
        if not self.path:
            return
        try:
            (self.path / name).write_text(value)
        except OSError:
            self.path = None                                   # not allowed: stay quiet from now on

    def _set(self, on: bool) -> None:
        self._write("brightness", "1" if on else "0")

    def _cancel(self) -> None:
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        self._stop = threading.Event()

    def on(self) -> None:
        self._cancel()
        self.history.append("on")
        self._set(True)

    def off(self) -> None:
        self._cancel()
        self.history.append("off")
        self._set(False)

    def blink(self, times: int, period: float = 0.25) -> None:
        self._cancel()
        self.history.append(f"blink{times}")
        stop = self._stop

        def run() -> None:
            for _ in range(times):
                self._set(True)
                if stop.wait(period / 2):
                    break
                self._set(False)
                if stop.wait(period / 2):
                    break
            self._set(False)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def saved(self) -> None:
        self.blink(2, 0.4)

    def error(self) -> None:
        self.blink(5, 0.15)


class Recorder:
    def __init__(self, settings: Settings, led: Led | None = None):
        self.s = settings
        self.led = led or Led()
        self.proc: subprocess.Popen | None = None
        self.part: Path | None = None
        self.final: Path | None = None
        self.started = 0.0
        self.lock = threading.RLock()
        self.saved: list[Path] = []
        self._timer: threading.Timer | None = None
        self.s.clips_dir.mkdir(parents=True, exist_ok=True)

    @property
    def recording(self) -> bool:
        return self.proc is not None

    def free_mb(self) -> float:
        return shutil.disk_usage(self.s.clips_dir).free / 1e6

    def toggle(self) -> None:
        with self.lock:
            self.stop() if self.recording else self.start()

    def start(self) -> bool:
        with self.lock:
            if self.recording:
                return True
            if self.free_mb() < self.s.min_free_mb:
                log.error("Card almost full (%.0f MB free) — not recording", self.free_mb())
                self.led.error()
                return False
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.final = self.s.clips_dir / f"clip_{stamp}.mp4"
            n = 1
            while self.final.exists():                         # two clips in the same second
                self.final = self.s.clips_dir / f"clip_{stamp}_{n}.mp4"
                n += 1
            self.part = self.final.with_name(self.final.name + ".part")
            cmd = self.s.camera_command() + ["-o", str(self.part)]
            log.info("Recording %s", self.final.name)
            # the camera prints a status line per frame: send it to a file (a pipe nobody reads
            # fills up and freezes the camera mid-clip)
            self.camera_log = self.s.clips_dir / ".camera.log"
            try:
                with self.camera_log.open("wb") as logf:
                    self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            except OSError as e:
                log.error("Could not start the camera: %s", e)
                self.proc = None
                self.led.error()
                return False
            self.started = time.monotonic()
            self.led.on()
            threading.Thread(target=self._watch, args=(self.proc,), daemon=True).start()
            self._timer = threading.Timer(self.s.max_clip_s, self._time_limit)
            self._timer.daemon = True
            self._timer.start()
            return True

    def _time_limit(self) -> None:
        log.info("Clip reached %.0f s — stopping", self.s.max_clip_s)
        self.stop()

    def _watch(self, proc: subprocess.Popen) -> None:
        """The camera process ending on its own means it failed (no camera, card full...)."""
        proc.wait()
        with self.lock:
            if self.proc is proc:                              # not stopped by us
                try:
                    err = self.camera_log.read_text(errors="replace").strip()[-500:]
                except OSError:
                    err = ""
                log.error("Camera stopped unexpectedly (exit %s): %s", proc.returncode, err)
                self.proc = None
                self._finish(ok=False)

    def stop(self) -> Path | None:
        with self.lock:
            proc, self.proc = self.proc, None
            if proc is None:
                return None
            if self._timer:
                self._timer.cancel()
            proc.send_signal(signal.SIGINT)                    # lets the camera finish the mp4 cleanly
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            return self._finish(ok=True)

    def _finish(self, ok: bool) -> Path | None:
        part, final = self.part, self.final
        self.part = self.final = None
        if ok and part and part.exists() and part.stat().st_size > 0:
            part.rename(final)
            self.saved.append(final)
            log.info("Saved %s (%.1f s, %.1f MB)", final.name, time.monotonic() - self.started,
                     final.stat().st_size / 1e6)
            self.led.saved()
            return final
        if part and part.exists():
            part.unlink()
        self.led.error()
        return None


def shutdown(recorder: Recorder) -> None:
    log.info("Button held — shutting down")
    recorder.stop()
    recorder.led.blink(3, 0.6)
    time.sleep(2)
    subprocess.run(["systemctl", "poweroff"], check=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from gpiozero import Button

    settings = Settings()
    recorder = Recorder(settings)
    held = {"flag": False}
    button = Button(settings.button_gpio, pull_up=True, bounce_time=0.05, hold_time=settings.hold_s)

    def on_held() -> None:
        held["flag"] = True
        shutdown(recorder)

    def on_released() -> None:
        if not held["flag"]:
            recorder.toggle()
        held["flag"] = False

    button.when_held = on_held
    button.when_released = on_released
    signal.signal(signal.SIGTERM, lambda *_: (recorder.stop(), os._exit(0)))
    log.info("Ready: press the button to record (clips in %s)", settings.clips_dir)
    recorder.led.blink(1, 1.0)
    signal.pause()


if __name__ == "__main__":
    main()
