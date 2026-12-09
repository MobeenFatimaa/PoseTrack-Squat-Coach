# Squat Pose Counter & Live Biomechanics Dashboard
Real-time computer vision squat tracker and biomechanics dashboard powered by **Python**, **OpenCV**, and **MediaPipe Pose**.
A modular, real-time computer vision fitness application built with **Python, OpenCV, and MediaPipe Pose** to detect body landmarks, validate starting posture, count squat repetitions with smoothed joint-angle tracking, and render a scale-aware analytics dashboard alongside the live or recorded video feed.

---
![Squat Pose Counter Preview](assets/squat_demo3.gif)

---

## Key Features

### 1. Starting Pose Calibration (`pose_setup.py`)

- Automatically selects the more visible side (left or right shoulder, hip, knee, and ankle).
- Checks landmark visibility, top/bottom frame margins, and standing knee angle before enabling repetition counting.
- Requires holding a valid starting stance for a configurable number of consecutive frames before calibration is complete.

### 2. Smoothed Squat Repetition & Depth Tracking (`squat_counter.py`)

- Computes interior hip–knee–ankle angles and applies Exponential Moving Average (EMA) smoothing to reduce landmark jitter.
- Tracks:
  - Total squat repetitions.
  - Current movement stage (UP / DOWN).
  - Per-repetition duration.
  - Deepest knee angle reached.
  - Per-repetition squat depth history.
- Automatically cleans up incomplete or abandoned descent attempts if the user stands back up before reaching the target depth.

### 3. Scale-Aware Live Analytics Dashboard (`dashboard.py`)

- Renders a normalized mini pose skeleton tracker.
- Displays:
  - Live repetition counter.
  - Current movement stage.
  - Current and deepest knee angles.
  - Squat depth progress bar.
  - Session timer.
  - Last repetition duration.
  - Average squat depth.
  - Wrapped real-time coaching cues.
- Dynamically scales panel width, typography, and spacing relative to video height for consistent visualization.

### 4. Flexible Video Input, Export & Hotkeys (`main.py`)

- Supports video files and live webcams (`--source 0`).
- Allows customization of squat angle thresholds.
- Supports optional annotated video recording.
- Automatically falls back between video codecs when necessary:
  - AVC1 / H264
  - XVID (`.avi`)
  - MP4V

---
## Demo

### Real-Time Squat Tracking & Multi-Joint Analytics
![Squat Analytics Demo](assets/squat_demo2.gif)

### Additional Session / Form View

![Squat Session Demo](assets/squat_demo1.gif)

---

## Project Structure

```text
Squat-pose/
│
├── main.py              # CLI entry point, video capture, window scaling,
│                        # recording and hotkeys
│
├── pose_utils.py        # MediaPipe Pose wrapper, landmark extraction
│                        # and angle calculation
│
├── pose_setup.py        # Visibility, framing and starting-stance
│                        # calibration logic
│
├── squat_counter.py     # EMA angle smoothing, state machine,
│                        # repetition timing and depth tracking
│
├── dashboard.py         # Side-by-side live analytics panel
│                        # and pose mini-canvas
│
└── requirements.txt     # Python dependencies
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/MobeenFatimaa/Squat-pose.git
```

```bash
cd Squat-pose
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Run with Default Video Source

Uses `squat_test1.mp4` as the default input:

```bash
python main.py
```

### Run with Live Webcam

Starts webcam input and disables video recording:

```bash
python main.py --source 0 --no-record
```

### Customize Squat Thresholds and Calibration

```bash
python main.py --source squat_test1.mp4 --down-angle 90.0 --up-angle 165.0 --hold-frames 15 --output annotated_squat.mp4
```

---

## Command-Line Options

| Flag | Default | Description |
|---|---|---|
| `--source` | `squat_test1.mp4` | Path to a video file or integer webcam index (e.g., `0`). |
| `--output` | `output.mp4` | Output path for the annotated side-by-side video. |
| `--no-record` | `False` | Skip writing an output video file during the session. |
| `--down-angle` | `95.0` | Knee angle threshold (degrees) for reaching squat bottom (DOWN). |
| `--up-angle` | `160.0` | Knee angle threshold (degrees) for standing completion (UP). |
| `--hold-frames` | `10` | Number of consecutive valid frames required to lock the starting pose. |

---

## Interactive Controls

| Key | Action |
|---|---|
| `q` | Quit the session and release resources. |
| `r` | Reset repetition counter, metrics, and session timer. |
| `c` | Recalibrate starting pose and reset session metrics. |
| `f` | Toggle fullscreen / windowed display mode. |

---

## Notes & Limitations

- **Single-Subject Tracking:** MediaPipe Pose tracks a single primary subject per instance. Keep one person clearly visible from shoulder to ankle for optimal tracking accuracy.
- **2D Camera Geometry:** Joint angles are calculated using 2D image coordinates and depend on camera angle, distance, and lighting conditions.

---

## Author

**Mobeen Fatima**  
Machine Learning & Data Science Practitioner | Computer Vision & AI Projects

- **GitHub:** [@MobeenFatimaa](https://github.com/MobeenFatimaa)
- **Kaggle:** [@mobeenfatimah](https://www.kaggle.com/mobeenfatimah)
