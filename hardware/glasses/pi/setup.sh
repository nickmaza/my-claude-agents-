#!/usr/bin/env bash
# Install the camera glasses recorder on Raspberry Pi OS (Bookworm or newer).
# Run from this folder:  sudo ./setup.sh
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run with sudo: sudo ./setup.sh" >&2
  exit 1
fi
OWNER="${SUDO_USER:-pi}"
HOME_DIR="$(getent passwd "$OWNER" | cut -d: -f6)"
HERE="$(cd "$(dirname "$0")" && pwd)"

echo "Installing packages..."
apt-get update -q
apt-get install -y -q rpicam-apps python3-gpiozero python3-lgpio

echo "Installing the recorder..."
install -d /opt/glasses
install -m 755 "$HERE/recorder.py" "$HERE/upload.py" /opt/glasses/
if [ ! -f /etc/default/glasses-recorder ]; then
  sed "s#^CLIPS_DIR=.*#CLIPS_DIR=$HOME_DIR/clips#" "$HERE/glasses-recorder.conf" > /etc/default/glasses-recorder
fi
install -d -o "$OWNER" -g "$OWNER" "$HOME_DIR/clips"
install -m 644 "$HERE/glasses-recorder.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now glasses-recorder

echo
echo "Checking the camera..."
if rpicam-hello --list-cameras 2>&1 | grep -q "imx708"; then
  echo "Camera Module 3 found."
else
  echo "No Camera Module 3 found: check the ribbon cable (contacts facing the board at both ends)."
fi
echo
echo "Done. Press the button to record; the green light stays on while recording."
echo "Settings: /etc/default/glasses-recorder    Log: journalctl -u glasses-recorder -f"
