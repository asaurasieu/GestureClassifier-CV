import time
import math
from pathlib import Path
from threading import Lock

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Change between sleep.jpg and wink.jpg
IMAGE_PATH = Path("src/sleep.jpg")

MODEL_PATH = Path("models/face_landmarker.task")
WINDOW_NAME = "EAR Threshold selector"

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

current_ear = None
ear_lock = Lock()


def resize_to_height(img, target_height):
    height, width = img.shape[:2]
    new_width = int(width * target_height / height)

    return cv2.resize(img, (new_width, target_height))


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


def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global current_ear

    with ear_lock:
        if not result.face_landmarks:
            current_ear = None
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

        if left_ear is None or right_ear is None:
            current_ear = None
        else:
            current_ear = (left_ear, right_ear)


def create_landmarker(delegate):
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH),
            delegate=delegate,
        ),
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_faces=1,
        result_callback=on_result,
    )

    return vision.FaceLandmarker.create_from_options(options)


def init_landmarker():
    try:
        landmarker = create_landmarker(
            python.BaseOptions.Delegate.GPU
        )
        print("GPU initialized successfully")
        return landmarker

    except (RuntimeError, ValueError):
        landmarker = create_landmarker(
            python.BaseOptions.Delegate.CPU
        )
        print("CPU initialized successfully")
        return landmarker


def main():
    meme = cv2.imread(str(IMAGE_PATH))

    if meme is None:
        raise FileNotFoundError(IMAGE_PATH)

    meme_display = resize_to_height(meme, 480)

    landmarker = init_landmarker()
    cap = cv2.VideoCapture(0)

    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        cv2.createTrackbar(
            "EAR threshold x100",
            WINDOW_NAME,
            20,
            50,
            lambda value: None,
        )

        stream_start = time.monotonic()
        last_timestamp = -1
        last_print = 0

        while True:
            ret, frame = cap.read()

            if not ret:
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

            threshold = cv2.getTrackbarPos(
                "EAR threshold x100", WINDOW_NAME
            ) / 100

            webcam_display = resize_to_height(frame, 480)

            with ear_lock:
                ear = current_ear

            if ear is not None:

                left_ear, right_ear = ear

                left_closed = left_ear < threshold
                right_closed = right_ear < threshold

                if left_closed and right_closed:
                    expression = "Both eyes closed"

                elif left_closed and not right_closed:
                    expression = "Left wink"

                elif right_closed and not left_closed:
                    expression = "Right wink"

                else:
                    expression = "Neutral"

                cv2.putText(
                    webcam_display,
                    f"Left EAR: {left_ear:.3f}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    webcam_display,
                    f"Right EAR: {right_ear:.3f}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    webcam_display,
                    expression,
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                if time.monotonic() - last_print >= 0.5:
                    print(
                        f"Left: {left_ear:.3f} | "
                        f"Right: {right_ear:.3f} | "
                        f"Threshold: {threshold:.2f} | "
                        f"{expression}"
                    )
                    last_print = time.monotonic()

            combined = cv2.hconcat([
                webcam_display,
                meme_display,
            ])

            cv2.imshow(WINDOW_NAME, combined)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()