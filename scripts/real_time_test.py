import json
import os
import sys
import time
import cv2
import numpy as np
from tensorflow.keras.models import load_model

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.helpers import (
    FRAMES_PER_SEQUENCE,
    HAND_LANDMARKER_PATH,
    LABEL_MAP_PATH,
    MODEL_META_PATH,
    MODEL_PATH,
    MonotonicTimestamp,
    create_hand_landmarker,
    detect_hands_only,
    draw_landmarks,
    extract_hand_keypoints,
    transform_sequence,
)
from utils.ui import (
    AA,
    FONT,
    GREEN,
    GREY,
    WHITE,
    glass_panel,
    wrap_text,
)

# ---- Config ----
SEQUENCE_LENGTH = FRAMES_PER_SEQUENCE
CONFIDENCE_THRESHOLD = 0.70
STABLE_FRAMES_REQUIRED = 5
NO_HAND_CLEAR_FRAMES = 10      # clear rolling sequence after N frames with no hand
RELEASE_FRAMES_TO_REPEAT = 6   # allow signing the same word again after brief release
SENTENCE_MAX = 60

# ---- UI layout ----
MARGIN = 20
PADDING = 22
RADIUS = 22


def load_model_metadata():
    if os.path.exists(MODEL_META_PATH):
        with open(MODEL_META_PATH, 'r') as f:
            meta = json.load(f)
        return meta.get('feature_mode', 'raw')
    print("WARNING: model_meta.json not found — assuming legacy 'raw' feature mode.")
    return 'raw'


def main():
    model = load_model(MODEL_PATH)
    feature_mode = load_model_metadata()

    with open(LABEL_MAP_PATH, 'r') as f:
        label_map = json.load(f)
    idx_to_word = {v: k for k, v in label_map.items()}
    print(f"Loaded model ({len(idx_to_word)} classes, feature_mode='{feature_mode}')")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    hand_landmarker = create_hand_landmarker(HAND_LANDMARKER_PATH)
    timestamps = MonotonicTimestamp()

    sequence = []
    sentence = []
    last_prediction = None
    stable_count = 0
    committed_word = None
    no_hand_frames = 0
    release_frames = 0

    prev_time = time.time()
    fps = 0.0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            curr_time = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(curr_time - prev_time, 1e-6))
            prev_time = curr_time

            hand_result = detect_hands_only(frame, hand_landmarker, timestamps.next_ms())
            draw_landmarks(frame, hand_result)
            hand_detected = bool(hand_result.hand_landmarks)

            predicted_word = None
            confidence = 0.0

            if hand_detected:
                no_hand_frames = 0
                keypoints = extract_hand_keypoints(hand_result)
                sequence.append(keypoints)
                sequence = sequence[-SEQUENCE_LENGTH:]

                if len(sequence) == SEQUENCE_LENGTH:
                    features = transform_sequence(np.array(sequence, dtype=np.float32), feature_mode=feature_mode)
                    input_data = np.expand_dims(features, axis=0)
                    res = model(input_data, training=False).numpy()[0]
                    predicted_idx = int(np.argmax(res))
                    confidence = float(res[predicted_idx])

                    if confidence >= CONFIDENCE_THRESHOLD:
                        predicted_word = idx_to_word[predicted_idx]
                        release_frames = 0

                        if predicted_word == last_prediction:
                            stable_count += 1
                        else:
                            stable_count = 1
                            last_prediction = predicted_word

                        if stable_count >= STABLE_FRAMES_REQUIRED and predicted_word != committed_word:
                            sentence.append(predicted_word)
                            sentence = sentence[-SENTENCE_MAX:]
                            committed_word = predicted_word
                    else:
                        # Reset stability cleanly whenever confidence drops
                        last_prediction = None
                        stable_count = 0
                        release_frames += 1
                        if release_frames >= RELEASE_FRAMES_TO_REPEAT:
                            committed_word = None
            else:
                no_hand_frames += 1
                last_prediction = None
                stable_count = 0
                release_frames += 1
                if release_frames >= RELEASE_FRAMES_TO_REPEAT:
                    committed_word = None
                if no_hand_frames >= NO_HAND_CLEAR_FRAMES:
                    sequence.clear()

            # ---------------- Draw UI ----------------
            h, w, _ = frame.shape

            left_x, left_y = MARGIN, MARGIN
            left_w, left_h = 330, h - 2 * MARGIN

            top_x, top_y = left_x + left_w + MARGIN, MARGIN
            top_w, top_h = min(420, w - top_x - MARGIN), 110

            glass_panel(frame, left_x, left_y, left_w, left_h, r=RADIUS, shadow_pad=40, shadow_alpha=0.45, sheen_top=0.16)
            glass_panel(frame, top_x, top_y, top_w, top_h, r=RADIUS, shadow_pad=40, shadow_alpha=0.45, sheen_top=0.16)

            # ---- Left panel: sentence ----
            tx = left_x + PADDING
            cv2.putText(frame, "SENTENCE", (tx, left_y + PADDING + 14), FONT, 0.55, (200, 200, 200), 1, AA)

            line_h = 38
            text_top = left_y + PADDING + 60
            max_text_w = left_w - 2 * PADDING
            max_lines = max(1, (left_y + left_h - PADDING - text_top) // line_h + 1)

            lines = wrap_text(' '.join(sentence), FONT, 0.9, 2, max_text_w)
            while len(lines) > max_lines and sentence:
                sentence.pop(0)
                lines = wrap_text(' '.join(sentence), FONT, 0.9, 2, max_text_w)

            for i, line in enumerate(lines):
                cv2.putText(frame, line, (tx, text_top + i * line_h), FONT, 0.9, WHITE, 2, AA)

            # ---- Top panel: word + percentage + confidence bar ----
            px = top_x + PADDING
            if predicted_word:
                cv2.putText(frame, predicted_word.upper(), (px, top_y + 55), FONT, 1.4, GREEN, 3, AA)

                pct_text = f"{confidence * 100:.0f}%"
                (pw, _), _ = cv2.getTextSize(pct_text, FONT, 0.9, 2)
                cv2.putText(frame, pct_text, (top_x + top_w - PADDING - pw, top_y + 55), FONT, 0.9, WHITE, 2, AA)

                bar_x0, bar_x1 = px, top_x + top_w - PADDING
                bar_y = top_y + 68
                cv2.line(frame, (bar_x0, bar_y), (bar_x1, bar_y), (90, 90, 90), 4, AA)
                fill_x = int(bar_x0 + (bar_x1 - bar_x0) * confidence)
                cv2.line(frame, (bar_x0, bar_y), (fill_x, bar_y), GREEN, 4, AA)
            else:
                cv2.putText(frame, "WAITING...", (px, top_y + 55), FONT, 1.0, GREY, 2, AA)

            cv2.putText(
                frame,
                f"FPS: {fps:.0f}  |  Hands: {'YES' if hand_detected else 'NO'}  |  C: Clear  Q: Quit",
                (px, top_y + top_h - PADDING + 6),
                FONT,
                0.45,
                (210, 210, 210),
                1,
                AA,
            )

            cv2.imshow('Sign Language Recognition', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                sentence.clear()
                sequence.clear()
                last_prediction = None
                stable_count = 0
                committed_word = None
                release_frames = 0
    finally:
        hand_landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
