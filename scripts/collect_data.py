import math
import os
import sys
import time
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.helpers import (
    FRAMES_PER_SEQUENCE,
    HAND_LANDMARKER_PATH,
    LANDMARKS_DIR,
    MonotonicTimestamp,
    WORDS_FILE,
    create_hand_landmarker,
    detect_hands_only,
    draw_landmarks,
    extract_hand_keypoints,
    load_words,
)
from utils.ui import (
    AA,
    AMBER,
    BLUE,
    FONT,
    GREEN,
    GREY,
    ORANGE,
    RED,
    WHITE,
    fit_scale,
    glass_panel,
    keycap,
    progress_bar,
    put_centered,
)

# ---- CONFIG ----
SEQUENCES_PER_WORD = 60
USE_COUNTDOWN = True      # set to False to start recording instantly on SPACE
COUNTDOWN_SECONDS = 3

# ---- UI layout ----
MARGIN = 16
PADDING = 18
RADIUS = 20


def next_sequence_index(word_path):
    """Return the smallest unused non-negative integer index past existing numeric files."""
    max_idx = -1
    count = 0
    for f in os.listdir(word_path):
        if not f.endswith('.npy'):
            continue
        count += 1
        stem = os.path.splitext(f)[0]
        if stem.isdigit():
            max_idx = max(max_idx, int(stem))
    return count, max_idx + 1


def draw_ui(
    frame,
    word,
    word_idx,
    total_words,
    completed_count,
    frames_done,
    state,
    state_color,
    hand_detected,
    fps,
    recording,
    paused,
    toast,
    countdown=None,
):
    H, W = frame.shape[:2]
    t = time.time()

    # Edge glow while recording: green = hand OK, red = hand lost
    if recording and not paused:
        cv2.rectangle(frame, (0, 0), (W - 1, H - 1), GREEN if hand_detected else RED, 4)

    # ================= Top-left: word card =================
    top_h = 96
    status_w = 230
    word_w = min(340, W - 3 * MARGIN - status_w)
    glass_panel(frame, MARGIN, MARGIN, word_w, top_h, r=RADIUS)

    lx = MARGIN + PADDING
    inner_w = word_w - 2 * PADDING
    cv2.putText(frame, f"WORD {word_idx + 1}/{total_words}", (lx, MARGIN + 28), FONT, 0.5, GREY, 1, AA)

    seq_text = f"SEQ {min(completed_count + 1, SEQUENCES_PER_WORD)}/{SEQUENCES_PER_WORD}"
    (sw, _), _ = cv2.getTextSize(seq_text, FONT, 0.5, 1)
    cv2.putText(frame, seq_text, (MARGIN + word_w - PADDING - sw, MARGIN + 28), FONT, 0.5, WHITE, 1, AA)

    word_text = word.upper()
    cv2.putText(
        frame,
        word_text,
        (lx, MARGIN + 64),
        FONT,
        fit_scale(word_text, 1.2, 2, inner_w),
        WHITE,
        2,
        AA,
    )
    progress_bar(frame, lx, lx + inner_w, MARGIN + 82, completed_count / SEQUENCES_PER_WORD, BLUE, 8)

    # ================= Top-right: status =================
    sx = W - MARGIN - status_w
    glass_panel(frame, sx, MARGIN, status_w, top_h, r=RADIUS)

    radius = 7 + (int(2 * math.sin(t * 6)) if (recording and not paused) else 0)
    cv2.circle(frame, (sx + PADDING + 8, MARGIN + 31), radius, state_color, -1, AA)
    state_inner = status_w - 2 * PADDING - 26
    cv2.putText(
        frame,
        state,
        (sx + PADDING + 28, MARGIN + 39),
        FONT,
        fit_scale(state, 0.8, 2, state_inner),
        state_color,
        2,
        AA,
    )

    hand_color = GREEN if hand_detected else RED
    hand_text = "HANDS DETECTED" if hand_detected else "NO HANDS"
    cv2.putText(frame, hand_text, (sx + PADDING, MARGIN + 66), FONT, 0.55, hand_color, 1, AA)
    cv2.putText(frame, f"FPS {fps:.0f}", (sx + PADDING, MARGIN + 85), FONT, 0.5, GREY, 1, AA)

    # ================= Bottom: frame progress + key hints =================
    bh = 104
    bx, by = MARGIN, H - MARGIN - bh
    bw = W - 2 * MARGIN
    glass_panel(frame, bx, by, bw, bh, r=RADIUS)

    ix0, ix1 = bx + PADDING, bx + bw - PADDING
    cv2.putText(frame, f"FRAME {frames_done}/{FRAMES_PER_SEQUENCE}", (ix0, by + 28), FONT, 0.6, WHITE, 1, AA)
    pct = f"{int(100 * frames_done / FRAMES_PER_SEQUENCE)}%"
    (pw, _), _ = cv2.getTextSize(pct, FONT, 0.6, 1)
    cv2.putText(frame, pct, (ix1 - pw, by + 28), FONT, 0.6, GREEN, 1, AA)
    progress_bar(frame, ix0, ix1, by + 44, frames_done / FRAMES_PER_SEQUENCE, GREEN, 10)

    if countdown is not None:
        space_desc = "Cancel"
    elif recording:
        space_desc = "Resume" if paused else "Pause"
    else:
        space_desc = "Start"
    kx, ky = ix0, by + 62
    kx = keycap(frame, kx, ky, "SPACE", space_desc)
    kx = keycap(frame, kx, ky, "R", "Retry")
    kx = keycap(frame, kx, ky, "S", "Skip word")
    kx = keycap(frame, kx, ky, "C", "Countdown")
    keycap(frame, kx, ky, "Q", "Quit")

    # ================= Overlays =================
    if countdown is not None:
        cd_text = str(countdown)
        (cd_w, cd_h), _ = cv2.getTextSize(cd_text, FONT, 3.0, 8)
        cv2.putText(frame, cd_text, (W // 2 - cd_w // 2, H // 2 + cd_h // 2), FONT, 3.0, RED, 8, AA)

    if recording and not paused and not hand_detected:
        pw_, ph_ = 280, 44
        py_ = MARGIN + top_h + 14
        glass_panel(frame, W // 2 - pw_ // 2, py_, pw_, ph_, r=22)
        put_centered(frame, "SHOW YOUR HAND", W // 2, py_ + 29, 0.7, RED, 2)

    if toast is not None and t < toast[2]:
        tw_, th_ = 260, 44
        ty_ = by - 14 - th_
        glass_panel(frame, W // 2 - tw_ // 2, ty_, tw_, th_, r=22)
        put_centered(frame, toast[0], W // 2, ty_ + 29, 0.7, toast[1], 2)


def main():
    words = load_words(WORDS_FILE)
    print(f"Words to collect: {words}")

    word_paths = {}
    existing_counts = {}
    next_indices = {}
    for word in words:
        word_path = os.path.join(LANDMARKS_DIR, word)
        os.makedirs(word_path, exist_ok=True)
        count, next_idx = next_sequence_index(word_path)
        existing_counts[word] = count
        next_indices[word] = next_idx
        word_paths[word] = word_path
        print(f"  {word}: {count} sequences already recorded (next file: {next_idx}.npy)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    hand_landmarker = create_hand_landmarker(HAND_LANDMARKER_PATH)
    timestamps = MonotonicTimestamp()
    prev_time = time.time()
    fps = 0.0
    toast = None
    use_countdown = USE_COUNTDOWN

    try:
        for word_idx, word in enumerate(words):
            word_path = word_paths[word]
            completed = existing_counts[word]
            file_idx = next_indices[word]
            remaining = SEQUENCES_PER_WORD - completed

            if remaining <= 0:
                print(f"'{word}' already has {completed} sequences — skipping")
                continue

            print(f"\n=== Collecting '{word}' — need {remaining} more sequences ===")

            while completed < SEQUENCES_PER_WORD:
                sequence = []
                recording = False
                paused = False
                action = None          # 'save' | 'retry' | 'skip' | 'quit'
                countdown_end = None

                while action is None:
                    ret, frame = cap.read()
                    if not ret:
                        action = 'quit'
                        break
                    frame = cv2.flip(frame, 1)

                    hand_result = detect_hands_only(frame, hand_landmarker, timestamps.next_ms())
                    draw_landmarks(frame, hand_result)
                    hand_detected = bool(hand_result.hand_landmarks)

                    now = time.time()
                    fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
                    prev_time = now

                    countdown = None
                    if countdown_end is not None:
                        time_left = countdown_end - now
                        if time_left <= 0:
                            countdown_end = None
                            recording = True
                            paused = False
                        else:
                            countdown = math.ceil(time_left)

                    if countdown is not None:
                        state, state_color = f"STARTING IN {countdown}...", RED
                    elif recording and paused:
                        state, state_color = "PAUSED", BLUE
                    elif recording:
                        state, state_color = "RECORDING", GREEN
                    else:
                        state, state_color = "READY", ORANGE

                    draw_ui(
                        frame,
                        word,
                        word_idx,
                        len(words),
                        completed,
                        len(sequence),
                        state,
                        state_color,
                        hand_detected,
                        fps,
                        recording,
                        paused,
                        toast,
                        countdown,
                    )

                    cv2.imshow('Data Collection', frame)
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord('q'):
                        action = 'quit'
                    elif key == ord('s') and not recording:
                        action = 'skip'
                    elif key == ord('r'):
                        action = 'retry'
                    elif key == ord('c') and not recording and countdown_end is None:
                        use_countdown = not use_countdown
                        toast = (f"COUNTDOWN {'ON' if use_countdown else 'OFF'}", AMBER, time.time() + 1.0)
                    elif key == ord(' '):
                        if countdown_end is not None:
                            countdown_end = None
                        elif not recording:
                            if use_countdown:
                                countdown_end = time.time() + COUNTDOWN_SECONDS
                            else:
                                recording = True
                                paused = False
                        else:
                            paused = not paused

                    if action is not None:
                        break

                    if recording and not paused and hand_detected:
                        sequence.append(extract_hand_keypoints(hand_result))

                    if recording and len(sequence) >= FRAMES_PER_SEQUENCE:
                        action = 'save'

                if action == 'quit':
                    print("\nData collection stopped by user.")
                    return

                elif action == 'skip':
                    print(f"  Skipping '{word}'")
                    toast = (f"SKIPPED {word.upper()}", AMBER, time.time() + 1.2)
                    break

                elif action == 'retry':
                    print(f"  Retrying sequence {completed + 1}")
                    toast = ("SEQUENCE DISCARDED", AMBER, time.time() + 1.0)
                    continue

                elif action == 'save':
                    arr = np.array(sequence, dtype=np.float32)
                    while os.path.exists(os.path.join(word_path, f"{file_idx}.npy")):
                        file_idx += 1
                    save_path = os.path.join(word_path, f"{file_idx}.npy")
                    np.save(save_path, arr)
                    completed += 1
                    file_idx += 1
                    print(f"  Saved {word}/{os.path.basename(save_path)}  shape={arr.shape}")
                    toast = (f"SAVED  {completed}/{SEQUENCES_PER_WORD}", GREEN, time.time() + 1.0)

        print("\nData collection complete!")
    finally:
        hand_landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
