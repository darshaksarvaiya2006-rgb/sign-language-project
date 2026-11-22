import cv2
import json
import os
import numpy as np
import sys
import time
sys.path.append('..')
from utils.helpers import create_hand_landmarker, detect_hands_only, draw_landmarks, extract_hand_keypoints
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- Load model + label map ----
model = load_model(os.path.join(BASE_DIR, '..', 'models', 'sign_model.keras'))

with open(os.path.join(BASE_DIR, '..', 'models', 'label_map.json'), 'r') as f:
    label_map = json.load(f)

idx_to_word = {v: k for k, v in label_map.items()}

# ---- Config ----
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.7
SENTENCE_MAX = 60

# ---- UI layout ----
MARGIN = 20      # gap between panels and screen edge
PADDING = 22     # gap between panel edge and its content
RADIUS = 22      # corner roundness

sequence = []
sentence = []
last_prediction = None
stable_count = 0
predicted_word = None
confidence = 0.0

prev_time = time.time()
fps = 0.0

cap = cv2.VideoCapture(0)
hand_landmarker = create_hand_landmarker('../models/hand_landmarker.task')
frame_timestamp = 0


# ---------------- UI helpers ----------------
def rounded_mask(h, w, x, y, rw, rh, r):
    """Anti-aliased rounded rectangle mask (uint8, 0-255)."""
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (x + r, y), (x + rw - r, y + rh), 255, -1)
    cv2.rectangle(m, (x, y + r), (x + rw, y + rh - r), 255, -1)
    for cx, cy in [(x + r, y + r), (x + rw - r, y + r),
                   (x + r, y + rh - r), (x + rw - r, y + rh - r)]:
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return m


def glass_panel(img, x, y, w, h, r=RADIUS):
    """Floating frosted-glass panel: shadow + blurred backdrop + tint + border."""
    H, W = img.shape[:2]
    x, y = max(x, 0), max(y, 0)
    w, h = min(w, W - x), min(h, H - y)

    # 1) Grab backdrop BEFORE the shadow so the glass isn't darkened by it
    backdrop = img[y:y + h, x:x + w].copy()

    # 2) Soft drop shadow (slightly offset downward)
    pad = 40
    rx0, ry0 = max(x - pad, 0), max(y - pad, 0)
    rx1, ry1 = min(x + w + pad, W), min(y + h + pad, H)
    roi = img[ry0:ry1, rx0:rx1]
    sm = rounded_mask(ry1 - ry0, rx1 - rx0, x - rx0, y - ry0 + 8, w, h, r)
    sm = cv2.GaussianBlur(sm, (0, 0), 14).astype(np.float32) / 255.0 * 0.45
    roi[:] = (roi.astype(np.float32) * (1 - sm[..., None])).astype(np.uint8)

    # 3) Frosted backdrop (blur at low-res for speed)
    small = cv2.resize(backdrop, (max(w // 6, 1), max(h // 6, 1)))
    small = cv2.GaussianBlur(small, (0, 0), 3)
    blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # 4) Tint + vertical sheen (lighter at top, like light hitting glass)
    sheen = np.linspace(0.16, 0.03, h, dtype=np.float32)[:, None, None] * 255
    glass = blurred * 0.70 + 40 * 0.30 + sheen

    # 5) Composite through rounded mask
    pm = rounded_mask(h, w, 0, 0, w - 1, h - 1, r)
    alpha = (cv2.GaussianBlur(pm, (3, 3), 0).astype(np.float32) / 255.0)[..., None]
    dest = img[y:y + h, x:x + w]
    dest[:] = np.clip(glass * alpha + dest.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)

    # 6) Thin bright border
    cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    bm = np.zeros((h, w), np.uint8)
    cv2.polylines(bm, cnts, True, 255, 1, cv2.LINE_AA)
    b = (bm.astype(np.float32) / 255.0 * 0.45)[..., None]
    dest[:] = (dest.astype(np.float32) * (1 - b) + 255 * b).astype(np.uint8)


def wrap_text(text, font, scale, thickness, max_width):
    """Split text into lines that fit inside max_width."""
    lines, current = [], ""
    for word in text.split():
        test = f"{current} {word}".strip()
        if cv2.getTextSize(test, font, scale, thickness)[0][0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


FONT = cv2.FONT_HERSHEY_SIMPLEX

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    frame_timestamp += 1

    curr_time = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(curr_time - prev_time, 1e-6))
    prev_time = curr_time

    hand_result = detect_hands_only(frame, hand_landmarker, frame_timestamp)
    draw_landmarks(frame, hand_result)

    hand_detected = bool(hand_result.hand_landmarks)

    keypoints = extract_hand_keypoints(hand_result)
    sequence.append(keypoints)
    sequence = sequence[-SEQUENCE_LENGTH:]

    # Prediction - run every frame for smooth updates
    predicted_word = None
    confidence = 0.0
    if len(sequence) == SEQUENCE_LENGTH:
        input_data = np.expand_dims(sequence, axis=0)
        res = model.predict(input_data, verbose=0)[0]
        predicted_idx = np.argmax(res)
        confidence = res[predicted_idx]

        if confidence > CONFIDENCE_THRESHOLD:
            predicted_word = idx_to_word[predicted_idx]

            if predicted_word == last_prediction:
                stable_count += 1
            else:
                stable_count = 1
                last_prediction = predicted_word

            if stable_count >= 5 and (len(sentence) == 0 or sentence[-1] != predicted_word):
                sentence.append(predicted_word)
                sentence = sentence[-SENTENCE_MAX:]

    # ---------------- Draw UI ----------------
    h, w, _ = frame.shape

    # Floating panel geometry
    left_x, left_y = MARGIN, MARGIN
    left_w, left_h = 330, h - 2 * MARGIN

    top_x, top_y = left_x + left_w + MARGIN, MARGIN
    top_w, top_h = min(420, w - top_x - MARGIN), 110

    glass_panel(frame, left_x, left_y, left_w, left_h)
    glass_panel(frame, top_x, top_y, top_w, top_h)

    # ---- Left panel: sentence fills row by row ----
    tx = left_x + PADDING
    cv2.putText(frame, "SENTENCE", (tx, left_y + PADDING + 14),
                FONT, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    LINE_H = 38
    text_top = left_y + PADDING + 60
    max_text_w = left_w - 2 * PADDING
    max_lines = max(1, (left_y + left_h - PADDING - text_top) // LINE_H + 1)

    lines = wrap_text(' '.join(sentence), FONT, 0.9, 2, max_text_w)
    # Panel full -> drop the oldest words so the newest always stays visible
    while len(lines) > max_lines and sentence:
        sentence.pop(0)
        lines = wrap_text(' '.join(sentence), FONT, 0.9, 2, max_text_w)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (tx, text_top + i * LINE_H),
                    FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    # ---- Top panel: word + percentage + confidence bar ----
    px = top_x + PADDING
    if predicted_word:
        cv2.putText(frame, predicted_word.upper(), (px, top_y + 55),
                    FONT, 1.4, (0, 255, 128), 3, cv2.LINE_AA)

        # Percentage, right-aligned inside the panel
        pct_text = f"{confidence * 100:.0f}%"
        (pw, _), _ = cv2.getTextSize(pct_text, FONT, 0.9, 2)
        cv2.putText(frame, pct_text, (top_x + top_w - PADDING - pw, top_y + 55),
                    FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        # Confidence bar
        bar_x0, bar_x1 = px, top_x + top_w - PADDING
        bar_y = top_y + 68
        cv2.line(frame, (bar_x0, bar_y), (bar_x1, bar_y), (90, 90, 90), 4, cv2.LINE_AA)
        fill_x = int(bar_x0 + (bar_x1 - bar_x0) * float(confidence))
        cv2.line(frame, (bar_x0, bar_y), (fill_x, bar_y), (0, 255, 128), 4, cv2.LINE_AA)
    else:
        cv2.putText(frame, "WAITING...", (px, top_y + 55),
                    FONT, 1.0, (190, 190, 190), 2, cv2.LINE_AA)

    cv2.putText(frame, f"FPS: {fps:.0f}  |  Hands: {'YES' if hand_detected else 'NO'}",
                (px, top_y + top_h - PADDING + 6),
                FONT, 0.5, (210, 210, 210), 1, cv2.LINE_AA)

    cv2.imshow('Sign Language Recognition', frame)

    # ---- Keys: q = quit, c = clear sentence ----
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        sentence.clear()

cap.release()
cv2.destroyAllWindows()