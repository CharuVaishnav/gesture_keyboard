# Gesture Keyboard

A webcam-driven virtual keyboard you type on with hand gestures — no mouse, no physical keys. Built with OpenCV, MediaPipe hand tracking, and pynput for OS-level keystroke injection.

Hold your index fingertip over a key on the on-screen QWERTY layout and let it dwell there for a moment — the key fires and the character is typed into whatever window has focus, just like a real keyboard.

## Features

- On-screen QWERTY + digits + Space/Backspace/Enter layout, rendered as a semi-transparent overlay on the live camera feed
- Real-time index fingertip tracking via MediaPipe's hand landmarker
- Dwell-to-select typing: hover a key for ~600ms to press it, with a fill-ring showing progress
- Smoothed fingertip tracking to reduce jitter
- Keystrokes injected at the OS level via `pynput`, so they land in any focused application (Notepad, browser, etc.)
- Live typed-text buffer shown on screen and echoed to the terminal

## Requirements

- Python 3.9+
- A webcam

## Setup

```bash
git clone https://github.com/CharuVaishnav/gesture_keyboard.git
cd gesture_keyboard
pip install -r requirements.txt
```

The MediaPipe hand landmark model (`hand_landmarker.task`) is already included in the repo, so no separate download is needed.

## Run

```bash
python gesture_keyboard.py
```

A "Gesture Keyboard" window will open showing your mirrored webcam feed with the keyboard overlay.

## Controls

- **Dwell-to-select**: hold your index fingertip still over a key for ~600ms to type it. Move off the key to arm it for the next press.
- **ESC**: quit.

## Tip

Click into the window you want to type into (e.g. Notepad) before gesturing — keystrokes go to whichever window currently has OS focus, not to the camera preview window.

## Tech stack

- [OpenCV](https://opencv.org/) — camera capture and rendering
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) — hand landmark detection
- [NumPy](https://numpy.org/) — smoothing and vector math
- [pynput](https://pynput.readthedocs.io/) — OS-level keystroke injection
