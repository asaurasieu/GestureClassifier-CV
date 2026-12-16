import time
from pathlib import Path 
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

current_expression = "neutral"

def resize_to_height(img, target_height): 
    height, width = img.shape[:2]
    scale = target_height / height 
    new_width = int(width * scale)
    return cv2.resize(img, (new_width, target_height))


def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global current_expression
    if not result.face_blendshapes:
        current_expression = "neutral"
        return 
    shapes = {c.category_name: c.score for c in result.face_blendshapes[0]}
    jaw_open = shapes.get("jawOpen", 0.0)
    
    if jaw_open > 0.4:
        current_expression = "mouth_open"
    else:
        current_expression = "neutral"
    print(f"Expression: {current_expression}")

def create_landmarker(delegate: python.BaseOptions.Delegate):
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="models/face_landmarker.task",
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
        landmarker = create_landmarker(python.BaseOptions.Delegate.GPU)
        print("GPU delegate initialized successfully")
        return landmarker
    except (RuntimeError, ValueError):
        landmarker = create_landmarker(python.BaseOptions.Delegate.CPU)
        print("CPU delegate initialized successfully")
        return landmarker


def main():
    landmarker = init_landmarker()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        landmarker.close()
        raise SystemExit("Error: Could not open webcam")

    stream_start = time.time()
    try:
        mouth_open_bgr = cv2.imread("src/mouth_open.jpg", cv2.IMREAD_COLOR)
        if mouth_open_bgr is None:
            raise FileNotFoundError("Could not load meme image")

        meme_display = resize_to_height(mouth_open_bgr, 480)
        blank_display = meme_display.copy()
        blank_display[:] = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Can't receive frame from webcam")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = int((time.time() - stream_start) * 1000)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            landmarker.detect_async(mp_image, timestamp_ms)

            webcam_display = resize_to_height(frame, 480)
            right_panel = meme_display if current_expression == "mouth_open" else blank_display
            combined = cv2.hconcat([webcam_display, right_panel])
            cv2.imshow("CV Meme", combined)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()