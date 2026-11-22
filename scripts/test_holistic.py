import cv2
import sys
sys.path.append('..')
from utils.helpers import create_hand_landmarker, create_pose_landmarker, detect, draw_landmarks

cap = cv2.VideoCapture(0)
hand_landmarker = create_hand_landmarker('../models/hand_landmarker.task')
pose_landmarker = create_pose_landmarker('../models/pose_landmarker_lite.task')

frame_timestamp = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    frame_timestamp += 1
    hand_result, pose_result = detect(frame, hand_landmarker, pose_landmarker, frame_timestamp)
    draw_landmarks(frame, hand_result, pose_result)
    cv2.imshow('Landmarks Test', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()