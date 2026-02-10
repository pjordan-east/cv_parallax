# Computer Vision Parallax GUI

A real-time computer vision layered parallax GUI effect based on your head movement. It uses your webcam to track face position, then shifts a multi-window interface and background at different rates to simulate depth, perspective, and floating UI panels.

![Computer Vision Parallax GUI screenshot](assets/screenshot.png)

Head-tracked parallax GUI demo:

- Background image shifts opposite to head movement (X and Y) for depth illusion.
- Foreground floating app window remains in front with a pronounced drop shadow.
- Webcam-based face tracking drives the parallax in real time.
- Uses `pygame` for rendering (no Tk requirement).

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python parallax_demo.py
```

## Notes

- You may be prompted for camera permission.
- Sit centered in front of the webcam for best tracking.
- Replace `assets/background.png` if you want a different backdrop.
- If you already installed old dependencies, run `pip install -r requirements.txt --upgrade`.
- If camera access fails, the app shows a status line and falls back to mouse movement.
- On macOS, enable camera access for your terminal app in:
  `System Settings -> Privacy & Security -> Camera`.
