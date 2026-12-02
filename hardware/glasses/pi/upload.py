#!/usr/bin/env python3
"""Send recorded clips to the footage2robot server as a first-person job.

    python3 upload.py --server http://192.168.1.20:8000 --task "pick up the cup"

Every finished clip in CLIPS_DIR goes up in one job (up to 50 per job); uploaded clips are
moved to CLIPS_DIR/uploaded so they are never sent twice. Files are streamed from the
card, so large clips don't need to fit in the Pi's memory. Standard library only.

The server needs to be reachable from the Pi. If it has accounts turned on, pass a
Firebase ID token with --token (they expire after an hour); for a server on your own
network it is simpler to run it without accounts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
import urllib.error
import urllib.request
from pathlib import Path

MAX_CLIPS_PER_JOB = 50
CHUNK = 1 << 20


def load_settings(path: Path = Path("/etc/default/glasses-recorder")) -> None:
    """Pick up F2R_SERVER, F2R_TASK and CLIPS_DIR from the recorder's settings file."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#") and value.strip() and key.strip() not in os.environ:
            os.environ[key.strip()] = value.strip()


def pending_clips(clips_dir: Path) -> list[Path]:
    return sorted(p for p in clips_dir.glob("clip_*.mp4") if p.is_file())


def multipart(fields: dict[str, str], files: list[Path], boundary: str) -> tuple[int, callable]:
    """Size of a multipart/form-data body, and a function yielding it in chunks."""
    head = {k: (f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n').encode()
            for k, v in fields.items()}
    file_heads = [(f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{p.name}"\r\n'
                   f"Content-Type: video/mp4\r\n\r\n").encode() for p in files]
    tail = f"--{boundary}--\r\n".encode()
    size = (sum(map(len, head.values())) + sum(map(len, file_heads)) + sum(p.stat().st_size + 2 for p in files)
            + len(tail))

    def body():
        yield from head.values()
        for p, h in zip(files, file_heads):
            yield h
            with p.open("rb") as f:
                while chunk := f.read(CHUNK):
                    yield chunk
            yield b"\r\n"
        yield tail

    return size, body


def upload(server: str, clips: list[Path], config: dict, token: str | None = None, timeout: float = 600) -> dict:
    boundary = uuid.uuid4().hex
    size, body = multipart({"config": json.dumps(config)}, clips, boundary)
    req = urllib.request.Request(f"{server.rstrip('/')}/api/jobs", data=body(), method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    req.add_header("Content-Length", str(size))
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def main(argv: list[str] | None = None) -> int:
    load_settings()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", default=os.environ.get("F2R_SERVER"), help="e.g. http://192.168.1.20:8000")
    p.add_argument("--task", default=os.environ.get("F2R_TASK", "do the demonstrated task"),
                   help="Language instruction stored on every episode")
    p.add_argument("--marker-size", type=float, default=None,
                   help="Edge length in metres of the workspace marker, if it was on the table")
    p.add_argument("--split", action="store_true", help="Split long clips into episodes on pauses")
    p.add_argument("--token", default=os.environ.get("F2R_TOKEN"), help="Firebase ID token, if the server needs one")
    p.add_argument("--clips-dir", default=os.environ.get("CLIPS_DIR", str(Path.home() / "clips")))
    p.add_argument("--keep", action="store_true", help="Leave clips in place after uploading")
    p.add_argument("--dry-run", action="store_true", help="Only list what would be uploaded")
    args = p.parse_args(argv)
    if not args.server:
        p.error("--server (or F2R_SERVER) is required")

    clips_dir = Path(args.clips_dir)
    clips = pending_clips(clips_dir)
    if not clips:
        print("No new clips.")
        return 0
    config = {"view": "first_person", "task": args.task, "split": "auto" if args.split else "none"}
    if args.marker_size:
        config["marker_size_m"] = args.marker_size
    total_mb = sum(c.stat().st_size for c in clips) / 1e6
    print(f"{len(clips)} clip(s), {total_mb:.0f} MB -> {args.server}")
    if args.dry_run:
        for c in clips:
            print("  ", c.name)
        return 0

    done = clips_dir / "uploaded"
    for i in range(0, len(clips), MAX_CLIPS_PER_JOB):
        batch = clips[i:i + MAX_CLIPS_PER_JOB]
        try:
            job = upload(args.server, batch, config, args.token)
        except urllib.error.HTTPError as e:
            print(f"Upload failed ({e.code}): {e.read().decode(errors='replace')[:300]}", file=sys.stderr)
            return 1
        except OSError as e:
            print(f"Could not reach {args.server}: {e}", file=sys.stderr)
            return 1
        print(f"Job {job.get('id')} created with {len(batch)} clip(s).")
        if not args.keep:
            done.mkdir(exist_ok=True)
            for c in batch:
                c.rename(done / c.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
