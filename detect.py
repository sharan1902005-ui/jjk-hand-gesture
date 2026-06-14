import cv2
import h5py
import json
import numpy as np
import os
import shutil
import tempfile
import time
from collections import deque

from tensorflow.keras.models import load_model

from ui.domain_scene import DomainScene
from utils.mediapipe_helper import (
    detect_hands,
    draw_landmarks,
    extract_keypoints,
)


def load_compatible_model(model_path):
    try:
        return load_model(model_path, compile=False)
    except TypeError as exc:
        if "batch_shape" not in str(exc) and "DTypePolicy" not in str(exc):
            raise

    fd, temp_path = tempfile.mkstemp(suffix=".h5")
    os.close(fd)

    try:
        shutil.copy2(model_path, temp_path)

        with h5py.File(temp_path, "r+") as model_file:
            model_config = json.loads(model_file.attrs["model_config"])

            for layer in model_config["config"]["layers"]:
                config = layer.get("config", {})

                if layer.get("class_name") == "InputLayer" and "batch_shape" in config:
                    config["batch_input_shape"] = config.pop("batch_shape")

                dtype = config.get("dtype")
                if isinstance(dtype, dict) and dtype.get("class_name") == "DTypePolicy":
                    config["dtype"] = dtype.get("config", {}).get("name", "float32")

            model_file.attrs.modify("model_config", json.dumps(model_config))

        return load_model(temp_path, compile=False)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def predict_gesture(model, labels, sequence):
    input_data = np.expand_dims(np.array(sequence, dtype=np.float32), axis=0)
    prediction = model(input_data, training=False).numpy()[0]
    class_index = int(np.argmax(prediction))
    confidence = float(prediction[class_index])
    return str(labels[class_index]), confidence


def main():
    model = load_compatible_model("model/lstm_gesture.h5")
    labels = np.load("model/labels.npy")

    sequence_length = 30
    confidence_threshold = 0.85
    activation_buffer = 0.2
    target_fps = 45.0
    screen_width = 960
    screen_height = 540
    prediction_interval = 3

    candidate_gesture = None
    candidate_started_at = 0.0
    frame_index = 0
    last_prediction_text = "Waiting..."
    last_confidence = 0.0
    sequence = deque(maxlen=sequence_length)
    scene = DomainScene(width=screen_width, height=screen_height)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    window_name = "JJK Domain Expansion"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        loop_start = time.time()
        frame_index += 1
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        results = detect_hands(frame)
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)

        hud_frame = frame.copy()
        draw_landmarks(hud_frame, results)

        prediction_text = last_prediction_text
        confidence = last_confidence

        if len(sequence) == sequence_length and frame_index % prediction_interval == 0:
            prediction_text, confidence = predict_gesture(model, labels, sequence)
            last_prediction_text = prediction_text
            last_confidence = confidence

        now = time.time()
        is_confident = confidence > confidence_threshold

        if is_confident:
            if candidate_gesture != prediction_text:
                candidate_gesture = prediction_text
                candidate_started_at = now
            gesture_visible = now - candidate_started_at >= activation_buffer
            visible_domain = candidate_gesture
        else:
            candidate_gesture = None
            candidate_started_at = 0.0
            gesture_visible = False
            visible_domain = prediction_text

        scene.set_gesture_visible(visible_domain, gesture_visible, now)
        output = scene.render(
            webcam_frame=hud_frame,
            now=now,
            gesture=prediction_text,
            confidence=f"{confidence * 100:.1f}%" if confidence else "",
        )

        cv2.imshow(window_name, output)

        if cv2.waitKey(1) & 0xFF == 27:
            break

        elapsed = time.time() - loop_start
        frame_delay = 1.0 / target_fps
        if elapsed < frame_delay:
            time.sleep(frame_delay - elapsed)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
