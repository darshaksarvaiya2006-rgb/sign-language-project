import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---- Project paths (cwd-independent) ----
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
LANDMARKS_DIR = os.path.join(DATA_DIR, 'landmarks')
WORDS_FILE = os.path.join(DATA_DIR, 'words.txt')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
HAND_LANDMARKER_PATH = os.path.join(MODELS_DIR, 'hand_landmarker.task')
POSE_LANDMARKER_PATH = os.path.join(MODELS_DIR, 'pose_landmarker_lite.task')
MODEL_PATH = os.path.join(MODELS_DIR, 'sign_model.keras')
LABEL_MAP_PATH = os.path.join(MODELS_DIR, 'label_map.json')
MODEL_META_PATH = os.path.join(MODELS_DIR, 'model_meta.json')
TRAINING_REPORT_PATH = os.path.join(MODELS_DIR, 'training_report.png')

# ---- Sequence & feature constants ----
FRAMES_PER_SEQUENCE = 30
HAND_LANDMARKS = 21
HAND_COORDS = 3
HAND_SLOT_DIM = HAND_LANDMARKS * HAND_COORDS          # 63
HAND_FEATURE_DIM = HAND_SLOT_DIM * 2                  # 126

BaseOptions = mp_python.BaseOptions
VisionRunningMode = vision.RunningMode


class MonotonicTimestamp:
    """Strictly increasing millisecond timestamps for MediaPipe VIDEO mode."""

    def __init__(self):
        self._last_ms = -1

    def next_ms(self):
        now_ms = time.monotonic_ns() // 1_000_000
        if now_ms <= self._last_ms:
            now_ms = self._last_ms + 1
        self._last_ms = now_ms
        return now_ms


def create_hand_landmarker(model_path=HAND_LANDMARKER_PATH):
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def create_pose_landmarker(model_path=POSE_LANDMARKER_PATH):
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def detect(frame, hand_landmarker, pose_landmarker, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
    pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
    return hand_result, pose_result


def detect_hands_only(frame, hand_landmarker, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return hand_landmarker.detect_for_video(mp_image, timestamp_ms)


def draw_landmarks(image, hand_result, pose_result=None):
    h, w, _ = image.shape
    if hand_result.hand_landmarks:
        for hand in hand_result.hand_landmarks:
            for lm in hand:
                cv2.circle(image, (int(lm.x * w), int(lm.y * h)), 3, (0, 255, 0), -1)
    if pose_result is not None and pose_result.pose_landmarks:
        for pose in pose_result.pose_landmarks:
            for lm in pose:
                cv2.circle(image, (int(lm.x * w), int(lm.y * h)), 2, (255, 0, 0), -1)


def extract_hand_keypoints(hand_result):
    """Extract (126,) vector [left_hand(63), right_hand(63)] with collision guard."""
    lh = None
    rh = None
    if hand_result.hand_landmarks:
        for idx, hand in enumerate(hand_result.hand_landmarks):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float32).flatten()
            handedness = None
            if hand_result.handedness and idx < len(hand_result.handedness):
                handedness = hand_result.handedness[idx][0].category_name

            if handedness == 'Left':
                if lh is None:
                    lh = coords
                elif rh is None:
                    rh = coords
            else:
                if rh is None:
                    rh = coords
                elif lh is None:
                    lh = coords

    if lh is None:
        lh = np.zeros(HAND_SLOT_DIM, dtype=np.float32)
    if rh is None:
        rh = np.zeros(HAND_SLOT_DIM, dtype=np.float32)
    return np.concatenate([lh, rh]).astype(np.float32)


def is_hand_present(keypoints):
    """Return True if at least one hand slot has non-zero landmark coordinates."""
    return bool(np.any(keypoints != 0))


def _normalize_single_hand(hand_flat):
    """Wrist-center and scale-normalize a single (63,) hand vector."""
    if not np.any(hand_flat != 0):
        return np.zeros(HAND_SLOT_DIM, dtype=np.float32)
    pts = hand_flat.reshape(HAND_LANDMARKS, HAND_COORDS).astype(np.float32)
    wrist = pts[0].copy()
    centered = pts - wrist
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale > 1e-6:
        centered /= scale
    return centered.flatten()


def normalize_hand_keypoints(data):
    """
    Wrist-center and scale-normalize hand landmarks.
    Accepts shape (126,) or (T, 126) and returns the same shape as float32.
    Empty hand slots remain strictly zero.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] != HAND_FEATURE_DIM:
            raise ValueError(f"Expected ({HAND_FEATURE_DIM},), got {arr.shape}")
        lh = _normalize_single_hand(arr[:HAND_SLOT_DIM])
        rh = _normalize_single_hand(arr[HAND_SLOT_DIM:])
        return np.concatenate([lh, rh])

    if arr.ndim == 2:
        if arr.shape[1] != HAND_FEATURE_DIM:
            raise ValueError(f"Expected (T, {HAND_FEATURE_DIM}), got {arr.shape}")
        out = np.zeros_like(arr, dtype=np.float32)
        for t in range(arr.shape[0]):
            out[t, :HAND_SLOT_DIM] = _normalize_single_hand(arr[t, :HAND_SLOT_DIM])
            out[t, HAND_SLOT_DIM:] = _normalize_single_hand(arr[t, HAND_SLOT_DIM:])
        return out

    raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")


def transform_sequence(raw_seq, feature_mode='normalized'):
    """
    Convert a raw (T, 126) landmark sequence according to feature_mode:
      - 'raw':            raw image-space coordinates (T, 126)
      - 'normalized':     wrist-centered, scale-normalized hand shape (T, 126)
      - 'normalized_vel': normalized shape + raw wrist position deltas (T, 132)
    """
    arr = np.asarray(raw_seq, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != HAND_FEATURE_DIM:
        raise ValueError(f"Expected (T, {HAND_FEATURE_DIM}), got {arr.shape}")

    if feature_mode == 'raw':
        return arr

    norm = normalize_hand_keypoints(arr)
    if feature_mode == 'normalized':
        return norm

    if feature_mode == 'normalized_vel':
        T = arr.shape[0]
        vel = np.zeros((T, 6), dtype=np.float32)
        for t in range(1, T):
            # Left wrist delta (only when present in both frames)
            if np.any(arr[t, :HAND_SLOT_DIM] != 0) and np.any(arr[t - 1, :HAND_SLOT_DIM] != 0):
                vel[t, :3] = arr[t, :3] - arr[t - 1, :3]
            # Right wrist delta (only when present in both frames)
            if np.any(arr[t, HAND_SLOT_DIM:] != 0) and np.any(arr[t - 1, HAND_SLOT_DIM:] != 0):
                vel[t, 3:] = arr[t, HAND_SLOT_DIM:HAND_SLOT_DIM + 3] - arr[t - 1, HAND_SLOT_DIM:HAND_SLOT_DIM + 3]
        return np.concatenate([norm, vel], axis=1)

    raise ValueError(f"Unknown feature_mode: {feature_mode!r}")


def load_words(words_file=WORDS_FILE):
    with open(words_file, 'r') as f:
        return [line.strip() for line in f if line.strip()]
