import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def detect_hands(frame):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    return results

def extract_keypoints(results):
    keypoints = []

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]

        for lm in hand.landmark:
            keypoints.extend([lm.x, lm.y, lm.z])

    else:
        keypoints = np.zeros(63)

    return np.array(keypoints)

def draw_landmarks(frame, results):
    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )
