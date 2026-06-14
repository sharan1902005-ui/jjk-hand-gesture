import cv2
import numpy as np
import os
from utils.mediapipe_helper import detect_hands, draw_landmarks, extract_keypoints

# --------------------
# SETTINGS
# --------------------
GESTURES = [
    "InfiniteVoid",
    "MalevolentShrine",
    "HollowPurple"
]
NUM_SEQUENCES = 100             # Samples to collect
SEQUENCE_LENGTH = 30            # Frames per sample

gesture_index = 0
GESTURE_NAME = GESTURES[gesture_index]
DATA_PATH = os.path.join("data", "sequences", GESTURE_NAME)

os.makedirs(DATA_PATH, exist_ok=True)

cap = cv2.VideoCapture(0)

sequence_count = 0
recording = False
frames = []

print(f"Current gesture: {GESTURE_NAME}")
print("Press R to start recording | N for next gesture | Q to quit")



while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    results = detect_hands(frame)

    draw_landmarks(frame, results)

    cv2.putText(
        frame,
        f"Gesture: {GESTURE_NAME}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Samples: {sequence_count}/{NUM_SEQUENCES}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    if recording:

        keypoints = extract_keypoints(results)
        frames.append(keypoints)

        cv2.putText(
            frame,
            f"Recording {len(frames)}/{SEQUENCE_LENGTH}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if len(frames) == SEQUENCE_LENGTH:

            np.save(
                os.path.join(DATA_PATH, str(sequence_count)),
                np.array(frames)
            )

            print(f"Saved sample {sequence_count}")

            sequence_count += 1
            frames = []
            recording = False

    cv2.imshow("JJK Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):

        if sequence_count < NUM_SEQUENCES:
            print("Recording started...")
            recording = True
            frames = []

    elif key == ord("n"):

        if gesture_index < len(GESTURES) - 1:
            gesture_index += 1
            GESTURE_NAME = GESTURES[gesture_index]
            DATA_PATH = os.path.join("data", "sequences", GESTURE_NAME)
            os.makedirs(DATA_PATH, exist_ok=True)
            sequence_count = 0
            frames = []
            recording = False
            print(f"Switched to: {GESTURE_NAME}")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
