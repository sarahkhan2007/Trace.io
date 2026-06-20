"""
AR Air Drawing - Python + OpenCV + MediaPipe
============================================
Controls:
  ☝️  Index finger only UP   → Draw
  ✌️  Index + Middle UP      → Hover (lift pen)
  C                          → Clear canvas
  S                          → Save screenshot
  E                          → Toggle eraser
  +/-                        → Increase/decrease brush size
  1-6                        → Switch colors
  Q / ESC                    → Quit

Install dependencies:
  pip install opencv-python mediapipe numpy
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.65
)

# ── Landmark indices ───────────────────────────────────────────────────────────
TIP = {"thumb":4, "index":8, "middle":12, "ring":16, "pinky":20}
PIP = {"index":6, "middle":10}

# ── Color palette  (BGR) ──────────────────────────────────────────────────────
COLORS = {
    "1": ("Pink",    (180, 105, 255)),
    "2": ("Blue",    (235, 150,  90)),
    "3": ("Green",   (100, 210, 100)),
    "4": ("Yellow",  ( 30, 215, 250)),
    "5": ("Red",     ( 60,  80, 240)),
    "6": ("White",   (255, 255, 255)),
}
color_keys   = list(COLORS.keys())
color_index  = 0

def current_color():
    return COLORS[color_keys[color_index]][1]

def current_color_name():
    return COLORS[color_keys[color_index]][0]

# ── State ──────────────────────────────────────────────────────────────────────
brush_size   = 8
eraser_mode  = False
last_pt      = None
canvas       = None          # drawing layer, same size as frame
save_counter = 0

# ── Gesture detection ──────────────────────────────────────────────────────────
def get_gesture(lm, w, h):
    """Return ('draw'|'hover'|'idle'), (cx, cy)"""
    index_tip = lm[TIP["index"]]
    index_pip = lm[PIP["index"]]
    mid_tip   = lm[TIP["middle"]]
    mid_pip   = lm[PIP["middle"]]

    index_up  = index_tip.y < index_pip.y
    middle_up = mid_tip.y  < mid_pip.y

    cx = int(index_tip.x * w)
    cy = int(index_tip.y * h)

    if index_up and not middle_up:
        return "draw", (cx, cy)
    elif index_up and middle_up:
        return "hover", (cx, cy)
    else:
        return "idle", (cx, cy)

# ── Drawing helpers ────────────────────────────────────────────────────────────
def draw_stroke(canvas, pt1, pt2, color, size):
    cv2.line(canvas, pt1, pt2, color, size * 2, cv2.LINE_AA)
    cv2.circle(canvas, pt2, size, color, -1, cv2.LINE_AA)

def erase_stroke(canvas, pt, size):
    cv2.circle(canvas, pt, size * 3, (0, 0, 0, 0), -1)

def draw_cursor(frame, pt, gesture, color, size):
    if gesture == "draw":
        cv2.circle(frame, pt, size + 6, color, 2, cv2.LINE_AA)
        cv2.circle(frame, pt, 3, color, -1, cv2.LINE_AA)
    elif gesture == "hover":
        cv2.circle(frame, pt, 12, (100, 220, 100), 2, cv2.LINE_AA)
    else:
        cv2.circle(frame, pt, 8, (120, 120, 120), 1, cv2.LINE_AA)

def draw_ui(frame, gesture, color_name, brush, eraser, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent top bar
    cv2.rectangle(overlay, (0, 0), (w, 52), (20, 20, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Color swatches
    for i, k in enumerate(color_keys):
        name, bgr = COLORS[k]
        cx = 20 + i * 38
        cv2.circle(frame, (cx, 26), 13, bgr, -1, cv2.LINE_AA)
        if k == color_keys[color_index] and not eraser:
            cv2.circle(frame, (cx, 26), 15, (255, 255, 255), 2, cv2.LINE_AA)

    # Eraser indicator
    eraser_label = "ERASER ON" if eraser else ""
    cv2.putText(frame, eraser_label, (260, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 220, 255), 1, cv2.LINE_AA)

    # Brush size bar
    cv2.putText(frame, f"Size: {brush*2}px", (w - 160, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 160, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1, cv2.LINE_AA)

    # Gesture status bottom-left
    gesture_colors = {"draw": (80, 100, 240), "hover": (100, 210, 100), "idle": (130, 130, 130)}
    gesture_labels = {"draw": "Drawing", "hover": "Hovering", "idle": "No gesture"}
    g_color = gesture_colors.get(gesture, (130, 130, 130))
    g_label = gesture_labels.get(gesture, "")
    cv2.circle(frame, (18, h - 20), 7, g_color, -1, cv2.LINE_AA)
    cv2.putText(frame, g_label, (32, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, g_color, 1, cv2.LINE_AA)

    # Shortcuts hint
    hints = "[C]lear  [S]ave  [E]raser  [+/-] Size  [1-6] Color  [Q]uit"
    cv2.putText(frame, hints, (10, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1, cv2.LINE_AA)

# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    global canvas, last_pt, brush_size, eraser_mode, color_index, save_counter

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("❌  Could not open webcam. Check that it's connected and not used by another app.")
        return

    print("✅  Camera opened. Press Q or ESC to quit.")

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌  Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)          # mirror
        h, w  = frame.shape[:2]

        # Init canvas on first frame (or if resolution changed)
        if canvas is None or canvas.shape[:2] != (h, w):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # ── MediaPipe inference ────────────────────────────────────────────────
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        gesture = "idle"
        tip_pt  = None

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]

            # Draw skeleton
            mp_drawing.draw_landmarks(
                frame, lm, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )

            gesture, tip_pt = get_gesture(lm.landmark, w, h)
            color = (200, 200, 200) if eraser_mode else current_color()

            if gesture == "draw" and tip_pt:
                if eraser_mode:
                    erase_stroke(canvas, tip_pt, brush_size)
                else:
                    if last_pt:
                        draw_stroke(canvas, last_pt, tip_pt, color, brush_size)
                    else:
                        cv2.circle(canvas, tip_pt, brush_size, color, -1, cv2.LINE_AA)
                last_pt = tip_pt
            else:
                last_pt = None

            if tip_pt:
                draw_cursor(frame, tip_pt, gesture, color, brush_size)
        else:
            last_pt = None

        # ── Blend canvas onto frame ────────────────────────────────────────────
        # Brighten canvas pixels to make them pop on video
        mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        bg   = cv2.bitwise_and(frame,  frame,  mask=mask_inv)
        draw = cv2.bitwise_and(canvas, canvas, mask=mask)

        # Add glow effect: blend a blurred version for bloom
        blur = cv2.GaussianBlur(draw, (15, 15), 0)
        glow = cv2.addWeighted(draw, 1.0, blur, 0.6, 0)

        frame = cv2.add(bg, glow)

        # ── FPS ───────────────────────────────────────────────────────────────
        now      = time.time()
        fps      = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        # ── UI overlay ────────────────────────────────────────────────────────
        draw_ui(frame, gesture, current_color_name(), brush_size, eraser_mode, fps)

        cv2.imshow("AR Air Drawing", frame)

        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):           # Q or ESC → quit
            break
        elif key == ord('c'):               # Clear
            canvas[:] = 0
            print("🗑️  Canvas cleared")
        elif key == ord('s'):               # Save
            save_counter += 1
            # Composite: frame without UI + canvas
            composite = cv2.add(frame, glow)
            fname = f"ar_drawing_{save_counter:03d}.png"
            cv2.imwrite(fname, composite)
            print(f"💾  Saved {fname}")
        elif key == ord('e'):               # Toggle eraser
            eraser_mode = not eraser_mode
            print(f"✏️  Eraser {'ON' if eraser_mode else 'OFF'}")
        elif key == ord('+') or key == ord('='):
            brush_size = min(40, brush_size + 2)
            print(f"🖌️  Brush size: {brush_size*2}px")
        elif key == ord('-'):
            brush_size = max(2, brush_size - 2)
            print(f"🖌️  Brush size: {brush_size*2}px")
        elif chr(key) in color_keys:        # 1–6 color switch
            color_index = color_keys.index(chr(key))
            eraser_mode = False
            print(f"🎨  Color: {current_color_name()}")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("👋  Bye!")

if __name__ == "__main__":
    main()
