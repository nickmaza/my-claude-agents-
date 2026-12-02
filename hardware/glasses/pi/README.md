# Camera glasses software (Raspberry Pi Zero 2 W)

Press the button on the glasses to start recording, press again to stop. Each clip is one
demonstration. Then send the clips to footage2robot, which turns them into robot training data
using its **first-person** mode (hands only — no body needs to be in view).

| Light (green, on the Pi) | Meaning |
|---|---|
| on | recording |
| 2 slow blinks | clip saved |
| 5 fast blinks | problem — camera not found, or the card is full |
| 3 slow blinks | shutting down (button held 3 s) |

## 1. Prepare the SD card

1. Install **Raspberry Pi Imager** on your computer and choose
   *Raspberry Pi Zero 2 W* → *Raspberry Pi OS Lite (64-bit)* → your SD card.
2. Click **Edit settings** before writing: set a username and password, your Wi-Fi name and
   password, and on the *Services* tab turn on **SSH**.
3. Write the card, put it in the Pi, and power it from the power bank.

## 2. Wire it up

- **Camera:** Pi Zero camera cable from the Camera Module 3 Wide to the Pi's camera connector
  (metal contacts facing the board at both ends; lift the latch, slide in, press the latch down).
- **Button:** one leg to **GPIO 3 (pin 5)**, the other to **GND (pin 6)**. These are the 3rd pins
  in from the SD-card end, on the two rows of the header. No resistor needed.

## 3. Install

From your computer (replace `you` and `glasses.local` with your username and the Pi's name):

```bash
scp -r hardware/glasses/pi you@glasses.local:~/glasses-pi
ssh you@glasses.local
cd ~/glasses-pi && sudo ./setup.sh
```

It installs the camera tools, starts the recorder (and starts it on every boot) and checks
that the camera is found. Press the button: the green light should come on.

If the picture comes out upside down, set `ROTATION=180` in `/etc/default/glasses-recorder` and
run `sudo systemctl restart glasses-recorder`. Other settings (resolution, frame rate, maximum
clip length) are in the same file.

## 4. Record

- Look at your hands and the work, as you naturally would. Keep both hands in front of you.
- One clip per demonstration, or one long clip with clear pauses (then use `--split`).
- For positions measured from the table instead of your head, print the workspace marker
  (`footage2robot marker`, or `/api/marker.png` in the web app), lay it flat where you work and
  keep it in view. Measure its black square's edge length.

## 5. Send the clips to footage2robot

Run the footage2robot server somewhere the Pi can reach (your computer on the same Wi-Fi:
`footage2robot serve --host 0.0.0.0`). Then on the Pi:

```bash
python3 /opt/glasses/upload.py --server http://YOUR-COMPUTER-IP:8000 --task "stack the cups"
# with the marker on the table:      --marker-size 0.10
# long clips with pauses in them:    --split
```

All new clips go up as one job and move to `~/clips/uploaded`. Put `F2R_SERVER` (and `F2R_TASK`)
in `/etc/default/glasses-recorder` to skip typing them. Open the web app to watch the job and
download the datasets.

Or copy the clips off the card and use the web app: choose **Camera glasses** under *Camera*.

## Troubleshooting

| Problem | Fix |
|---|---|
| 5 fast blinks when pressing | `rpicam-hello --list-cameras` — if no camera, reseat the ribbon cable |
| Nothing happens | `journalctl -u glasses-recorder -f` shows what the recorder is doing |
| Card full | upload, then delete `~/clips/uploaded` |
| Upload fails with 401 | the server has accounts on: pass `--token`, or run it without accounts on your own network |

## Development

`test_pi.py` runs the recorder against a stand-in camera and the uploader against a real
footage2robot server, on any computer: `pytest hardware/glasses/pi/test_pi.py`.
