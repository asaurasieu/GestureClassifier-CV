# GestureClassifier-CV

Real-time computer vision demo that maps facial expressions and gestures to reaction images (“memes”) using [MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/guide) vision landmarkers. The project is built around Google’s AI Edge landmarker pipelines and community-hosted `.task` model bundles from [litert-community on Hugging Face](https://huggingface.co/litert-community).

## Overview

| Component | Role |
|-----------|------|
| **Face Landmarker** | Detects the face, outputs ~478 3D landmarks and 52 blendshape scores; drives the live meme app today (`main.py`). |
| **Hand Landmarker** | Palm detection + 21 landmarks per hand; planned for clap, OK, praying, open hands, etc. |
| **Pose Landmarker** | Full-body ~33 landmarks; planned together with hand detection for “one hand raised”. |

Reference architecture notes and gesture-to-task mapping are summarized from project research in [`notes.txt`](notes.txt).

## Gesture and expression mapping

Target assets and which landmarker(s) classify them:

| Asset | Primary task(s) | Gesture / expression |
|-------|-----------------|----------------------|
| `clap.jpg` | Hand Landmarker | Both hands move toward and away from each other (clap) |
| `ok.png` | Hand Landmarker | Thumb and index fingertips touch; other fingers extended |
| `one_hand_up.png` | Hand + Pose Landmarker | One open hand raised |
| `praying.jpg` | Hand Landmarker | Both palms together; fingertips pointing up |
| `sad.png` | Face Landmarker | Mouth corners down; inner eyebrows raised |
| `surprised.png` | Face Landmarker | Open mouth; eyes widened; eyebrows raised |
| `tongue_out.jpg` | Additional classifier | Visible tongue in mouth region (not a built-in blendshape task) |
| `two_hands_open.jpg` | Hand Landmarker | Both palms open with fingers extended |

Reaction images used by the current face-expression app live under `src/` (e.g. `mouth_open.jpg`, `sad2.jpg`, `sleep.jpg`, `wink.png`).

## MediaPipe landmarker pipelines (summary)

### Face Landmarker

Three bundled models:

1. **Face detection** — BlazeFace short-range (lightweight SSD + custom encoder; typical input 128×128).
2. **Face landmarks** — Full 3D mesh; **~478 landmarks** per face.
3. **Blendshapes** — **52** facial expression scores from landmark output.

**Use for:** sad, surprised (and related cues from landmarks / blendshapes).

### Hand Landmarker

1. **Palm detection** — BlazePalm (single-shot detector).
2. **Hand landmarks** — **21** 3D keypoints per hand (trained on ~30K real-world images).

**Use for:** clap, OK, praying, two open hands; combine with pose for raised hand.

### Pose Landmarker

1. **Pose detection** — People plus a few key pose landmarks.
2. **Pose landmarker** — **~33** 3D body landmarks in image and world coordinates (BlazePose + GHUM).

**Use with Hand Landmarker for:** one hand raised + body context.

Diagrams in the repo: [`Hand_Keypoints.png`](Hand_Keypoints.png), [`Pose_Keypoints.png`](Pose_Keypoints.png).

## Models

Store `.task` files under `models/`:

| Landmarker | Hugging Face repository | Local path |
|------------|-------------------------|------------|
| Face | [MediaPipe-FaceLandmarker](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) | `models/face_landmarker.task` |
| Hand (full) | [MediaPipe-HandLandmarker-Full](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) | `models/hand_landmarker.task` |
| Pose (lite) | [MediaPipe-PoseLandmarker-Lite](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite) | `models/pose_landmarker_lite.task` |

Download from the project root (filenames match each repo’s `main` branch):

```bash
mkdir -p models

curl -L "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task" \
  -o models/face_landmarker.task

curl -L "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task" \
  -o models/hand_landmarker.task

curl -L "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task" \
  -o models/pose_landmarker_lite.task
```

## Current application (`main.py`)

The live demo uses **Face Landmarker** in `LIVE_STREAM` mode with a webcam:

- **Eye Aspect Ratio (EAR)** on fixed eye landmark indices → `sleep` (held ≥1s), `wink` (held ≥150ms).
- **Blendshapes** → `mouth_open` (`jawOpen`), `sad2` (`mouthShrugLower` / `mouthShrugUpper`).
- Side-by-side UI: webcam (resized) + matching meme; press **`q`** to quit.

GPU delegate is tried first; the app falls back to CPU if GPU initialization fails.

## Threshold tuning (`threshold_selector.py`)

Interactive tool to calibrate EAR thresholds for sleep/wink against a reference image. Set `IMAGE_PATH` at the top of the file (e.g. `src/sleep.jpg` or `src/wink.png`), run the script, and use the live readout to tune values used in `main.py`.

## Setup

1. **Python 3.12** (or compatible environment; this repo may include a local venv such as `face_env/`).

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   Core packages: `mediapipe`, `opencv-contrib-python`, `numpy`.

3. Ensure `models/face_landmarker.task` exists (required for `main.py` and `threshold_selector.py`).

4. Run:

   ```bash
   python main.py
   ```

## Project layout

```
GestureClassifier-CV/
├── main.py                 # Webcam + face expressions → memes
├── threshold_selector.py   # EAR threshold calibration UI
├── config.py
├── notes.txt               # Landmarker reference & gesture mapping
├── models/                 # .task bundles (not always committed)
├── src/                    # Meme / gesture reference images
├── Hand_Keypoints.png
├── Pose_Keypoints.png
└── requirements.txt
```

## Sources

- Task behavior and architecture: [Google AI Edge — MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/guide) vision APIs.
- Pre-trained `.task` bundles: [litert-community](https://huggingface.co/litert-community) on Hugging Face.