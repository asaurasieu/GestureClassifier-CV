import time
import math
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Configuration

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/face_landmarker.task"

DISPLAY_HEIGHT = 480
MEME_WIDTH = 640

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

MEME_PATHS = {
    "mouth_open": BASE_DIR / "src/mouth_open.jpg",
    "sad2": BASE_DIR / "src/sad2.jpg",
    "sleep": BASE_DIR / "src/sleep.jpg",
    "wink": BASE_DIR / "src/wink.png",
}

current_expression = "neutral"
expression_lock = Lock()

eye_candidate = "neutral"
eye_candidate_since = 0


# Image preprocessing

def resize_to_height(img, target_height):
    height, width = img.shape[:2]

    new_width = int(width * target_height / height)

    return cv2.resize(img, (new_width, target_height))


def fit_meme(img):
    height, width = img.shape[:2]

    scale = min(
        MEME_WIDTH / width,
        DISPLAY_HEIGHT / height,
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(img, (new_width, new_height))

    canvas = np.zeros(
        (DISPLAY_HEIGHT, MEME_WIDTH, 3),
        dtype=np.uint8,
    )

    x = (MEME_WIDTH - new_width) // 2
    y = (DISPLAY_HEIGHT - new_height) // 2

    canvas[y:y + new_height, x:x + new_width] = resized

    return canvas


def load_memes():
    memes = {}

    for name, path in MEME_PATHS.items():
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image is None:
            raise FileNotFoundError(
                f"Could not load meme: {path}"
            )

        memes[name] = fit_meme(image)

    return memes


# Geometric feature extraction

def calculate_ear(landmarks, indices, width, height):
    points = [
        (
            landmarks[i].x * width,
            landmarks[i].y * height,
        )
        for i in indices
    ]

    vertical_1 = math.dist(points[1], points[5])
    vertical_2 = math.dist(points[2], points[4])
    horizontal = math.dist(points[0], points[3])

    if horizontal == 0:
        return None

    return (vertical_1 + vertical_2) / (2 * horizontal)


# Expression classification

def classify_eyes(left_ear, right_ear):

    if left_ear is None or right_ear is None:
        return "neutral"

    if left_ear < 0.12 and right_ear < 0.12:
        return "sleep"

    if abs(left_ear - right_ear) > 0.08:

        if left_ear < 0.15 and right_ear > 0.16:
            return "wink"

        if right_ear < 0.15 and left_ear > 0.16:
            return "wink"

    return "neutral"


def classify_blendshapes(shapes):

    jaw_open = shapes.get("jawOpen", 0.0)

    mouth_shrug_lower = shapes.get(
        "mouthShrugLower", 0.0
    )

    mouth_shrug_upper = shapes.get(
        "mouthShrugUpper", 0.0
    )

    if mouth_shrug_lower > 0.8 and mouth_shrug_upper > 0.6:
        return "sad2"

    if jaw_open > 0.4:
        return "mouth_open"

    return "neutral"


def update_expression(expression):
    global current_expression

    with expression_lock:
        if expression != current_expression:
            current_expression = expression
            print(f"Expression: {current_expression}")


# Asynchronous inference callback

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global eye_candidate, eye_candidate_since

    if not result.face_landmarks:
        eye_candidate = "neutral"
        eye_candidate_since = timestamp_ms
        update_expression("neutral")
        return

    landmarks = result.face_landmarks[0]

    left_ear = calculate_ear(
        landmarks,
        LEFT_EYE,
        output_image.width,
        output_image.height,
    )

    right_ear = calculate_ear(
        landmarks,
        RIGHT_EYE,
        output_image.width,
        output_image.height,
    )

    eye_expression = classify_eyes(left_ear, right_ear)

    # Track how long the eye expression is maintained.

    if eye_expression != eye_candidate:
        eye_candidate = eye_expression
        eye_candidate_since = timestamp_ms

    duration = timestamp_ms - eye_candidate_since

    if eye_candidate == "sleep":
        if duration >= 1000:
            update_expression("sleep")
        else:
            update_expression("neutral")
        return

    if eye_candidate == "wink":
        if duration >= 150:
            update_expression("wink")
        else:
            update_expression("neutral")
        return

    # Otherwise, classify the facial blendshapes.

    if result.face_blendshapes:
        shapes = {
            c.category_name: c.score
            for c in result.face_blendshapes[0]
        }

        update_expression(classify_blendshapes(shapes))

    else:
        update_expression("neutral")


# MediaPipe initialization

def create_landmarker(delegate):
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH),
            delegate=delegate,
        ),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_faces=1,
        output_face_blendshapes=True,
        result_callback=on_result,
    )

    return vision.FaceLandmarker.create_from_options(options)


def init_landmarker():
    try:
        landmarker = create_landmarker(
            python.BaseOptions.Delegate.GPU
        )

        print("GPU delegate initialized successfully")
        return landmarker

    except (RuntimeError, ValueError):
        landmarker = create_landmarker(
            python.BaseOptions.Delegate.CPU
        )

        print("CPU delegate initialized successfully")
        return landmarker


# Application

def main():
    memes = load_memes()

    landmarker = init_landmarker()
    cap = cv2.VideoCapture(0)

    current_meme = np.zeros(
        (DISPLAY_HEIGHT, MEME_WIDTH, 3),
        dtype=np.uint8,
    )

    stream_start = time.monotonic()
    last_timestamp = -1

    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Error: Cannot receive frame")
                break

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            timestamp_ms = max(
                last_timestamp + 1,
                int((time.monotonic() - stream_start) * 1000),
            )

            last_timestamp = timestamp_ms

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            landmarker.detect_async(mp_image, timestamp_ms)

            webcam_display = resize_to_height(
                frame, DISPLAY_HEIGHT
            )

            with expression_lock:
                expression = current_expression

            if expression in memes:
                current_meme = memes[expression]

            combined = cv2.hconcat([
                webcam_display,
                current_meme,
            ])

            cv2.imshow("CV Meme", combined)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()