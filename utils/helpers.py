import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BaseOptions = mp_python.BaseOptions
VisionRunningMode = vision.RunningMode

def create_hand_landmarker(model_path='models/hand_landmarker.task'):
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return vision.HandLandmarker.create_from_options(options)

def create_pose_landmarker(model_path='models/pose_landmarker_lite.task'):
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return vision.PoseLandmarker.create_from_options(options)

def detect(frame, hand_landmarker, pose_landmarker, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
    pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
    return hand_result, pose_result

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

def detect_hands_only(frame, hand_landmarker, timestamp_ms):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
    return hand_result

def extract_hand_keypoints(hand_result):
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)
    if hand_result.hand_landmarks:
        for idx, hand in enumerate(hand_result.hand_landmarks):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand]).flatten()
            handedness = hand_result.handedness[idx][0].category_name
            if handedness == 'Left':
                lh = coords
            else:
                rh = coords
    return np.concatenate([lh, rh])







































# import cv2
# import numpy as np
# import mediapipe as mp
# from mediapipe.tasks import python as mp_python
# from mediapipe.tasks.python import vision

# BaseOptions = mp_python.BaseOptions
# VisionRunningMode = vision.RunningMode

# def create_hand_landmarker(model_path='models/hand_landmarker.task'):
#     options = vision.HandLandmarkerOptions(
#         base_options=BaseOptions(model_asset_path=model_path),
#         running_mode=VisionRunningMode.VIDEO,
#         num_hands=2,
#         min_hand_detection_confidence=0.5,
#         min_tracking_confidence=0.5
#     )
#     return vision.HandLandmarker.create_from_options(options)

# def detect(frame, hand_landmarker, timestamp_ms):
#     rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
#     hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
#     return hand_result

# def draw_landmarks(image, hand_result):
#     h, w, _ = image.shape
#     if hand_result.hand_landmarks:
#         for hand in hand_result.hand_landmarks:
#             for lm in hand:
#                 cv2.circle(image, (int(lm.x * w), int(lm.y * h)), 3, (0, 255, 0), -1)

# def extract_keypoints(hand_result):
#     lh = np.zeros(21 * 3)
#     rh = np.zeros(21 * 3)
#     if hand_result.hand_landmarks:
#         for idx, hand in enumerate(hand_result.hand_landmarks):
#             coords = np.array([[lm.x, lm.y, lm.z] for lm in hand]).flatten()
#             handedness = hand_result.handedness[idx][0].category_name
#             if handedness == 'Left':
#                 lh = coords
#             else:
#                 rh = coords
#     return np.concatenate([lh, rh])