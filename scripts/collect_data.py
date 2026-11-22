import cv2
import os
import time
import math
import numpy as np
import sys
sys.path.append('..')
from utils.helpers import create_hand_landmarker, detect_hands_only, draw_landmarks, extract_hand_keypoints

# ---- CONFIG ----
SEQUENCES_PER_WORD = 60
FRAMES_PER_SEQUENCE = 30
USE_COUNTDOWN = True   # set to False to start recording instantly when you press SPACE
COUNTDOWN_SECONDS = 3
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'landmarks')
WORDS_FILE = os.path.join(os.path.dirname(__file__), '..', 'data', 'words.txt')

# ---- UI layout ----
MARGIN = 16
PADDING = 18
RADIUS = 20
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# ---- Colors (BGR) ----
WHITE = (255, 255, 255)
GREY = (190, 190, 190)
GREEN = (0, 255, 128)
AMBER = (0, 200, 255)
ORANGE = (0, 165, 255)
BLUE = (255, 200, 100)
RED = (80, 80, 255)

# ---- Load word list ----
with open(WORDS_FILE, 'r') as f:
    words = [line.strip() for line in f if line.strip()]

print(f"Words to collect: {words}")

# Create folders and load progress
word_paths = {}
existing_counts = {}
for word in words:
    word_path = os.path.join(DATA_PATH, word)
    os.makedirs(word_path, exist_ok=True)
    existing = len([f for f in os.listdir(word_path) if f.endswith('.npy')])
    existing_counts[word] = existing
    word_paths[word] = word_path
    print(f"  {word}: {existing} sequences already recorded")


# ---------------- UI helpers ----------------
def rounded_mask(h, w, x, y, rw, rh, r):
    """Anti-aliased rounded rectangle mask (uint8, 0-255)."""
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (x + r, y), (x + rw - r, y + rh), 255, -1)
    cv2.rectangle(m, (x, y + r), (x + rw, y + rh - r), 255, -1)
    for cx, cy in [(x + r, y + r), (x + rw - r, y + r),
                   (x + r, y + rh - r), (x + rw - r, y + rh - r)]:
        cv2.circle(m, (cx, cy), r, 255, -1, AA)
    return m


def glass_panel(img, x, y, w, h, r=RADIUS):
    """Floating frosted-glass panel: shadow + blurred backdrop + tint + border."""
    H, W = img.shape[:2]
    x, y = max(x, 0), max(y, 0)
    w, h = min(w, W - x), min(h, H - y)
    r = min(r, h // 2, w // 2)

    backdrop = img[y:y + h, x:x + w].copy()

    # Soft drop shadow
    pad = 30
    rx0, ry0 = max(x - pad, 0), max(y - pad, 0)
    rx1, ry1 = min(x + w + pad, W), min(y + h + pad, H)
    roi = img[ry0:ry1, rx0:rx1]
    sm = rounded_mask(ry1 - ry0, rx1 - rx0, x - rx0, y - ry0 + 8, w, h, r)
    sm = cv2.GaussianBlur(sm, (0, 0), 14).astype(np.float32) / 255.0 * 0.40
    roi[:] = (roi.astype(np.float32) * (1 - sm[..., None])).astype(np.uint8)

    # Frosted backdrop (blur at low-res for speed)
    small = cv2.resize(backdrop, (max(w // 6, 1), max(h // 6, 1)))
    small = cv2.GaussianBlur(small, (0, 0), 3)
    blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # Tint + vertical sheen
    sheen = np.linspace(0.15, 0.03, h, dtype=np.float32)[:, None, None] * 255
    glass = blurred * 0.70 + 40 * 0.30 + sheen

    # Composite through rounded mask
    pm = rounded_mask(h, w, 0, 0, w - 1, h - 1, r)
    alpha_map = (cv2.GaussianBlur(pm, (3, 3), 0).astype(np.float32) / 255.0)[..., None]
    dest = img[y:y + h, x:x + w]
    dest[:] = np.clip(glass * alpha_map + dest.astype(np.float32) * (1 - alpha_map), 0, 255).astype(np.uint8)

    # Thin bright border
    cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    bm = np.zeros((h, w), np.uint8)
    cv2.polylines(bm, cnts, True, 255, 1, AA)
    b = (bm.astype(np.float32) / 255.0 * 0.45)[..., None]
    dest[:] = (dest.astype(np.float32) * (1 - b) + 255 * b).astype(np.uint8)


def fill_rounded(img, x, y, w, h, r, color, alpha=1.0):
    """Solid (optionally translucent) rounded rectangle."""
    H, W = img.shape[:2]
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > W or y + h > H:
        return
    r = min(r, h // 2, w // 2)
    m = rounded_mask(h, w, 0, 0, w - 1, h - 1, r)
    a = (cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32) / 255.0 * alpha)[..., None]
    roi = img[y:y + h, x:x + w]
    col = np.array(color, np.float32)
    roi[:] = (roi.astype(np.float32) * (1 - a) + col * a).astype(np.uint8)


def progress_bar(img, x0, x1, y, frac, color, thickness=8):
    """Rounded progress bar centered on y."""
    frac = max(0.0, min(1.0, frac))
    top = y - thickness // 2
    fill_rounded(img, x0, top, x1 - x0, thickness, thickness // 2, WHITE, 0.20)
    fw = int((x1 - x0) * frac)
    if fw > 0:
        fill_rounded(img, x0, top, max(fw, thickness), thickness, thickness // 2, color, 1.0)


def keycap(img, x, y, key, desc, h=26):
    """Draws a small keyboard-key chip + description. Returns next x."""
    (kw, _), _ = cv2.getTextSize(key, FONT, 0.5, 1)
    cap_w = kw + 16
    fill_rounded(img, x, y, cap_w, h, 6, WHITE, 0.25)
    cv2.putText(img, key, (x + 8, y + h - 8), FONT, 0.5, WHITE, 1, AA)
    (dw, _), _ = cv2.getTextSize(desc, FONT, 0.5, 1)
    cv2.putText(img, desc, (x + cap_w + 8, y + h - 8), FONT, 0.5, (220, 220, 220), 1, AA)
    return x + cap_w + 8 + dw + 24


def put_centered(img, text, cx, y, scale, color, thickness):
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(img, text, (cx - tw // 2, y), FONT, scale, color, thickness, AA)


def fit_scale(text, scale, thickness, max_w, min_scale=0.5):
    """Shrink font scale until the text fits max_w."""
    while scale > min_scale and cv2.getTextSize(text, FONT, scale, thickness)[0][0] > max_w:
        scale -= 0.05
    return scale


def draw_ui(frame, word, word_idx, total_words, seq_num, frames_done,
            state, state_color, hand_detected, fps,
            recording, paused, toast, countdown=None):
    H, W = frame.shape[:2]
    t = time.time()

    # Edge glow while recording: green = hand OK, red = hand lost
    if recording and not paused:
        cv2.rectangle(frame, (0, 0), (W - 1, H - 1), GREEN if hand_detected else RED, 4)

    # ================= Top-left: word card =================
    top_h = 96
    status_w = 230
    word_w = min(340, W - 3 * MARGIN - status_w)
    glass_panel(frame, MARGIN, MARGIN, word_w, top_h)

    lx = MARGIN + PADDING
    inner_w = word_w - 2 * PADDING
    cv2.putText(frame, f"WORD {word_idx + 1}/{total_words}", (lx, MARGIN + 28),
                FONT, 0.5, GREY, 1, AA)

    seq_text = f"SEQ {seq_num + 1}/{SEQUENCES_PER_WORD}"
    (sw, _), _ = cv2.getTextSize(seq_text, FONT, 0.5, 1)
    cv2.putText(frame, seq_text, (MARGIN + word_w - PADDING - sw, MARGIN + 28),
                FONT, 0.5, WHITE, 1, AA)

    word_text = word.upper()
    cv2.putText(frame, word_text, (lx, MARGIN + 64),
                FONT, fit_scale(word_text, 1.2, 2, inner_w), WHITE, 2, AA)
    progress_bar(frame, lx, lx + inner_w, MARGIN + 82, seq_num / SEQUENCES_PER_WORD, BLUE, 8)

    # ================= Top-right: status =================
    sx = W - MARGIN - status_w
    glass_panel(frame, sx, MARGIN, status_w, top_h)

    # Pulsing status dot
    radius = 7 + (int(2 * math.sin(t * 6)) if (recording and not paused) else 0)
    cv2.circle(frame, (sx + PADDING + 8, MARGIN + 31), radius, state_color, -1, AA)
    state_inner = status_w - 2 * PADDING - 26
    cv2.putText(frame, state, (sx + PADDING + 28, MARGIN + 39),
                FONT, fit_scale(state, 0.8, 2, state_inner), state_color, 2, AA)

    hand_color = GREEN if hand_detected else RED
    hand_text = "HANDS DETECTED" if hand_detected else "NO HANDS"
    cv2.putText(frame, hand_text, (sx + PADDING, MARGIN + 66), FONT, 0.55, hand_color, 1, AA)
    cv2.putText(frame, f"FPS {fps:.0f}", (sx + PADDING, MARGIN + 85), FONT, 0.5, GREY, 1, AA)

    # ================= Bottom: frame progress + key hints =================
    bh = 104
    bx, by = MARGIN, H - MARGIN - bh
    bw = W - 2 * MARGIN
    glass_panel(frame, bx, by, bw, bh)

    ix0, ix1 = bx + PADDING, bx + bw - PADDING
    cv2.putText(frame, f"FRAME {frames_done}/{FRAMES_PER_SEQUENCE}", (ix0, by + 28),
                FONT, 0.6, WHITE, 1, AA)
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
    # Big countdown number in the center
    if countdown is not None:
        cd_text = str(countdown)
        (cd_w, cd_h), _ = cv2.getTextSize(cd_text, FONT, 3.0, 8)
        cv2.putText(frame, cd_text, (W // 2 - cd_w // 2, H // 2 + cd_h // 2),
                    FONT, 3.0, RED, 8, AA)

    # Hand-lost warning
    if recording and not paused and not hand_detected:
        pw_, ph_ = 280, 44
        py_ = MARGIN + top_h + 14
        glass_panel(frame, W // 2 - pw_ // 2, py_, pw_, ph_, r=22)
        put_centered(frame, "SHOW YOUR HAND", W // 2, py_ + 29, 0.7, RED, 2)

    # Toast (saved / retry / skipped)
    if toast is not None and t < toast[2]:
        tw_, th_ = 260, 44
        ty_ = by - 14 - th_
        glass_panel(frame, W // 2 - tw_ // 2, ty_, tw_, th_, r=22)
        put_centered(frame, toast[0], W // 2, ty_ + 29, 0.7, toast[1], 2)


# ---------------- Main collection ----------------
cap = cv2.VideoCapture(0)
hand_landmarker = create_hand_landmarker(os.path.join(os.path.dirname(__file__), '..', 'models', 'hand_landmarker.task'))

prev_time = time.time()
fps = 0.0
toast = None   # (text, color, show_until)


def shutdown(message):
    cap.release()
    cv2.destroyAllWindows()
    print(message)
    sys.exit(0)


use_countdown = USE_COUNTDOWN

for word_idx, word in enumerate(words):
    word_path = word_paths[word]
    existing = existing_counts[word]
    remaining = SEQUENCES_PER_WORD - existing

    if remaining <= 0:
        print(f"'{word}' already has {existing} sequences — skipping")
        continue

    print(f"\n=== Collecting '{word}' — need {remaining} more sequences ===")

    seq_num = existing
    while seq_num < SEQUENCES_PER_WORD:
        sequence = []
        recording = False
        paused = False
        action = None          # 'save' | 'retry' | 'skip' | 'quit'
        countdown_end = None   # time when the countdown finishes, or None

        while action is None:
            ret, frame = cap.read()
            if not ret:
                action = 'quit'
                break
            frame = cv2.flip(frame, 1)
            frame_timestamp = int(time.time() * 1000)

            hand_result = detect_hands_only(frame, hand_landmarker, frame_timestamp)
            draw_landmarks(frame, hand_result)
            hand_detected = bool(hand_result.hand_landmarks)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
            prev_time = now

            # ---- Non-blocking countdown ----
            countdown = None
            if countdown_end is not None:
                time_left = countdown_end - now
                if time_left <= 0:
                    countdown_end = None
                    recording = True
                    paused = False
                else:
                    countdown = math.ceil(time_left)

            # ---- State label ----
            if countdown is not None:
                state, state_color = f"STARTING IN {countdown}...", RED
            elif recording and paused:
                state, state_color = "PAUSED", BLUE
            elif recording:
                state, state_color = "RECORDING", GREEN
            else:
                state, state_color = "READY", ORANGE

            draw_ui(frame, word, word_idx, len(words), seq_num, len(sequence),
                    state, state_color, hand_detected, fps,
                    recording, paused, toast, countdown)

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
                    countdown_end = None                               # cancel countdown
                elif not recording:
                    if use_countdown:
                        countdown_end = time.time() + COUNTDOWN_SECONDS  # start countdown
                    else:
                        recording = True                               # start instantly
                        paused = False
                else:
                    paused = not paused                                # pause / resume

            if action is not None:
                break

            if recording and not paused and hand_detected:
                sequence.append(extract_hand_keypoints(hand_result))

            if recording and len(sequence) >= FRAMES_PER_SEQUENCE:
                action = 'save'

        # ---- Handle what ended the capture loop ----
        if action == 'quit':
            shutdown("\nData collection stopped by user.")

        elif action == 'skip':
            print(f"  Skipping '{word}'")
            toast = (f"SKIPPED {word.upper()}", AMBER, time.time() + 1.2)
            break

        elif action == 'retry':
            print(f"  Retrying sequence {seq_num + 1}")
            toast = ("SEQUENCE DISCARDED", AMBER, time.time() + 1.0)
            continue

        elif action == 'save':
            arr = np.array(sequence)
            save_path = os.path.join(word_path, f"{seq_num}.npy")
            np.save(save_path, arr)
            print(f"  Saved {word}/{seq_num}.npy  shape={arr.shape}")
            toast = (f"SAVED  {seq_num + 1}/{SEQUENCES_PER_WORD}", GREEN, time.time() + 1.0)
            seq_num += 1

print("\nData collection complete!")
cap.release()
cv2.destroyAllWindows()