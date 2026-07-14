"""
Gesture-controlled virtual keyboard.

Webcam feed -> MediaPipe hand tracking -> dwell-to-type on an on-screen
QWERTY keyboard -> keystrokes injected into whatever window has OS focus
via pynput.

Install deps:
    pip install opencv-python mediapipe numpy pynput

Also requires the MediaPipe hand landmark model file "hand_landmarker.task"
next to this script (mediapipe's newer builds dropped the legacy
mp.solutions.hands API in favor of the Tasks API, which loads its model
from disk). Download it from:
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Run:
    python gesture_keyboard.py

Controls:
    Hold your index fingertip still over a key for ~600ms to "press" it
    (dwell-to-select). Move off the key to arm it for the next press.
    ESC to quit.
"""

import os
import time

import cv2
import mediapipe as mp
import numpy as np
from pynput.keyboard import Controller, Key

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------

FRAME_W, FRAME_H = 1280, 720

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

KEY_SIZE = 60
GAP = 8

DWELL_MS = 600          # hover time over a key required to "press" it
SMOOTH_ALPHA = 0.75     # heavier smoothing to damp fingertip jitter/flicker

DEBUG = False  # flip on to print live hover/dwell readings for tuning


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------

def _row(chars, y, key_w=KEY_SIZE, key_h=KEY_SIZE, frame_w=FRAME_W):
    """Lay out a horizontal row of same-size keys, centered on frame_w."""
    n = len(chars)
    row_w = n * key_w + (n - 1) * GAP
    x0 = (frame_w - row_w) // 2
    keys = []
    for i, ch in enumerate(chars):
        x = x0 + i * (key_w + GAP)
        keys.append({"char": ch, "x": x, "y": y, "w": key_w, "h": key_h})
    return keys


def build_layout():
    """Build the on-screen keyboard: digits row, QWERTY rows, bottom control row.

    Positioned in the lower two-thirds of the frame. Returns a flat list of
    {char, x, y, w, h} dicts.
    """
    top = FRAME_H // 3  # lower two-thirds starts here
    pitch = KEY_SIZE + GAP

    keys = []
    keys += _row(list("1234567890"), top)
    keys += _row(list("QWERTYUIOP"), top + pitch)
    keys += _row(list("ASDFGHJKL"), top + pitch * 2)
    keys += _row(list("ZXCVBNM"), top + pitch * 3)

    # bottom control row: SPACE (wide), BACKSPACE, ENTER
    bottom_y = top + pitch * 4
    space_w, bksp_w, enter_w = 300, 150, 150
    total_w = space_w + bksp_w + enter_w + 2 * GAP
    x0 = (FRAME_W - total_w) // 2

    keys.append({"char": "SPACE", "x": x0, "y": bottom_y, "w": space_w, "h": KEY_SIZE})
    keys.append({"char": "BACKSPACE", "x": x0 + space_w + GAP, "y": bottom_y,
                 "w": bksp_w, "h": KEY_SIZE})
    keys.append({"char": "ENTER", "x": x0 + space_w + bksp_w + 2 * GAP, "y": bottom_y,
                 "w": enter_w, "h": KEY_SIZE})

    return keys


_LABELS = {"SPACE": "SPACE", "BACKSPACE": "BKSP", "ENTER": "ENT"}


def draw_keyboard(frame, keys, hovered):
    """Draw a semi-transparent keyboard overlay on frame, highlighting `hovered`."""
    overlay = frame.copy()

    for key in keys:
        x, y, w, h = key["x"], key["y"], key["w"], key["h"]
        is_hovered = hovered is not None and key["char"] == hovered["char"] \
            and key["x"] == hovered["x"] and key["y"] == hovered["y"]

        color = (0, 200, 255) if is_hovered else (60, 60, 60)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (200, 200, 200), 1)

        label = _LABELS.get(key["char"], key["char"])
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5 if len(label) > 1 else 0.7
        thickness = 1 if len(label) > 1 else 2
        (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
        tx = x + (w - tw) // 2
        ty = y + (h + th) // 2
        text_color = (0, 0, 0) if is_hovered else (255, 255, 255)
        cv2.putText(overlay, label, (tx, ty), font, scale, text_color, thickness, cv2.LINE_AA)

    alpha = 0.75
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# ----------------------------------------------------------------------------
# Gesture helpers
# ----------------------------------------------------------------------------

def fingertip(lm, w, h):
    """Pixel position of the index fingertip (landmark 8)."""
    tip = lm[8]
    return int(tip.x * w), int(tip.y * h)


def smooth(prev, curr, a=SMOOTH_ALPHA):
    """Exponential smoothing: a*prev + (1-a)*curr. Works on scalars, tuples, arrays."""
    prev = np.array(prev, dtype=float)
    curr = np.array(curr, dtype=float)
    return a * prev + (1 - a) * curr


def hovered_key(pos, keys):
    """Return the key dict under `pos` (x, y), or None."""
    x, y = pos
    for key in keys:
        if key["x"] <= x <= key["x"] + key["w"] and key["y"] <= y <= key["y"] + key["h"]:
            return key
    return None


# ----------------------------------------------------------------------------
# Typing
# ----------------------------------------------------------------------------

def type_key(controller, char, buffer):
    """Send `char` to the OS via pynput and update the local display buffer."""
    if char == "SPACE":
        controller.press(Key.space)
        controller.release(Key.space)
        buffer.append(" ")
        print(" ", end="", flush=True)
    elif char == "BACKSPACE":
        controller.press(Key.backspace)
        controller.release(Key.backspace)
        if buffer:
            buffer.pop()
        print("\n[BACKSPACE]")
    elif char == "ENTER":
        controller.press(Key.enter)
        controller.release(Key.enter)
        buffer.append("\n")
        print()
    else:
        out = char.lower() if char.isalpha() else char
        controller.type(out)
        buffer.append(out)
        print(out, end="", flush=True)


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------

def main():
    base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
    landmarker_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )
    landmarker = mp.tasks.vision.HandLandmarker.create_from_options(landmarker_options)

    keys = build_layout()
    controller = Controller()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    buffer = []
    smoothed_pos = None
    dwell_key = None
    dwell_start = 0.0
    fired = False
    frame_idx = 0
    start_time = time.time()

    print("Gesture keyboard running. Hold your fingertip over a key to type it. ESC to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            frame_idx += 1
            timestamp_ms = int((time.time() - start_time) * 1000) + frame_idx
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            hovered = None
            progress = 0.0

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]

                raw_pos = fingertip(lm, FRAME_W, FRAME_H)
                smoothed_pos = raw_pos if smoothed_pos is None else smooth(smoothed_pos, raw_pos)
                pos = (int(smoothed_pos[0]), int(smoothed_pos[1]))

                hovered = hovered_key(pos, keys)
                now = time.time() * 1000

                if hovered is not dwell_key:
                    dwell_key = hovered
                    dwell_start = now
                    fired = False

                if hovered is not None:
                    elapsed = now - dwell_start
                    progress = min(elapsed / DWELL_MS, 1.0)
                    if not fired and elapsed >= DWELL_MS:
                        type_key(controller, hovered["char"], buffer)
                        fired = True

                if DEBUG:
                    print(f"hovered={hovered['char'] if hovered else None} "
                          f"progress={progress:.2f} fired={fired}")

                # dwell-progress ring: fills in as the fingertip lingers on a key
                if hovered is not None:
                    radius = 22
                    ring_color = (0, 255, 0) if fired else (0, 200, 255)
                    cv2.circle(frame, pos, radius, (90, 90, 90), 2)
                    end_angle = -90 + int(360 * progress)
                    cv2.ellipse(frame, pos, (radius, radius), 0, -90, end_angle, ring_color, 4)
                cv2.circle(frame, pos, 4, (0, 200, 255), -1)
            else:
                smoothed_pos = None
                dwell_key = None
                fired = False

            draw_keyboard(frame, keys, hovered)

            display_text = "".join(buffer)[-60:].replace("\n", "⏎ ")
            cv2.rectangle(frame, (0, 0), (FRAME_W, 50), (30, 30, 30), -1)
            cv2.putText(frame, display_text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Gesture Keyboard", frame)

            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
