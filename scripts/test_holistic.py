import os
import sys
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.helpers import (
    HAND_LANDMARKER_PATH,
    POSE_LANDMARKER_PATH,
    MonotonicTimestamp,
    create_hand_landmarker,
    create_pose_landmarker,
    detect,
    draw_landmarks,
)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    hand_landmarker = create_hand_landmarker(HAND_LANDMARKER_PATH)
    pose_landmarker = create_pose_landmarker(POSE_LANDMARKER_PATH)
    timestamps = MonotonicTimestamp()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            hand_result, pose_result = detect(
                frame, hand_landmarker, pose_landmarker, timestamps.next_ms()
            )
            draw_landmarks(frame, hand_result, pose_result)
            cv2.imshow('Hand + Pose Landmarks Test', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        hand_landmarker.close()
        pose_landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
