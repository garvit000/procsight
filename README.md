# 🛰️ Human Activity Recognition for On-board BAS Experiments
> **ISRO Problem Statement | Smart India Hackathon 2026 Prototype**  
> *Edge-AI Offline Video Assistant for Space Station Experiment Protocol Validation & Voice Guidance*

---

## 📌 Executive Summary

During Bio-Astronautics (BAS) missions and microgravity research onboard space stations, astronauts and payload specialists execute intricate, multi-step biological and chemical procedures. Missing a step or performing operations out of sequence can ruin rare specimens or invalidate flight experiments.

This system is an **offline, edge-compute assistant** that:
1. **Monitors manual experiments** using a local camera feed.
2. **Extracts 3D upper-body pose & dual-hand keypoints** in real-time via MediaPipe (no heavy deep learning object detectors needed).
3. **Classifies active experiment steps** using a sliding temporal window and a lightweight ML classifier (Random Forest / Gradient Boosting).
4. **Validates protocol sequence** using a deterministic state machine to catch **skipped steps**, **out-of-order execution**, and **unauthorized repetitions**.
5. **Issues instantaneous voice alerts** using completely offline Text-to-Speech (`pyttsx3`) with non-blocking audio queues and debouncing.
6. **Produces structured JSON audit logs** with timestamps, confidence scores, and compliance metrics.
7. **Presents a high-tech Streamlit telemetry dashboard** for live monitoring, interactive sequence testing, and log analysis.

---

## 🏗️ Architecture & Module Breakdown

```
├── sequence_config.json    # Experiment step definitions & alert prompt templates
├── capture.py              # Camera capture loop, preprocessing & local MP4 recording
├── perception.py           # MediaPipe Pose + Hands extraction & coordinate normalization
├── classifier.py           # Sliding-window temporal feature extractor & ML inference
├── sequence_validator.py   # Rule-based protocol sequence state machine & dwell debouncing
├── alerts.py               # Async offline TTS voice alerts (pyttsx3) with throttle
├── logger.py               # Structured JSON session logger & compliance metric calculator
├── train.py                # Standalone script to train classifier from ./data/<step_name>/*.mp4
├── record_data.py          # Interactive CLI tool to record training clips with visual countdown
├── main.py                 # Standalone OpenCV HUD application with keyboard hotkeys
├── dashboard.py            # Streamlit mission-control telemetry dashboard
├── generate_mock_dataset.py# Synthetic dataset generator for instant offline testing
├── requirements.txt        # Python dependency manifest
└── README.md               # Documentation & operation manual
```

---

## ⚡ Quick Start Guide

### 1. Environment Setup

```bash
# Create and activate a clean conda environment (Python 3.10 recommended)
conda create -n isro_bas python=3.10 -y
conda activate isro_bas

# Install dependencies
pip install -r requirements.txt
```

---

### 2. Instant Demo (Without Physical Camera or Dataset)

To test the system immediately with synthetic data:

```bash
# Step A: Generate sample video clips in ./data/
python generate_mock_dataset.py

# Step B: Train the classifier model
python train.py

# Step C: Launch the Streamlit Mission Control Dashboard
streamlit run dashboard.py
```

---

### 3. Recording Custom Training Data

Use the interactive recorder to record 4-second video clips for each experiment step directly from your webcam:

```bash
python record_data.py --camera 0
```

**Recorder Controls:**
- `[SPACE]` : Start 3-second countdown and record a clip
- `[N]` or `[TAB]` : Switch to next experiment step class
- `[P]` : Switch to previous step class
- `[Q]` : Quit recorder

Clips are automatically structured into:
```
data/
 ├── idle/
 ├── pick_sample_vial/
 ├── pipette_reagent/
 ├── vortex_mix/
 ├── insert_centrifuge/
 └── secure_latch/
```

---

### 4. Training the Step Classifier

Run the training pipeline to extract sliding-window kinematic features and train a Random Forest classifier:

```bash
python train.py --data_dir data --output models/step_classifier.pkl --window_size 30
```

---

### 5. Running the Real-Time OpenCV Assistant

Launch the standalone real-time monitor:

```bash
# Live camera mode
python main.py --camera 0

# Video file mode
python main.py --camera path/to/experiment_video.mp4

# With local video recording enabled
python main.py --camera 0 --record
```

**Keybindings in Live Window:**
- `[Q]` / `[ESC]` : Exit session & write structured JSON audit log
- `[R]` : Reset sequence state machine back to Step 1
- `[M]` : Mute/Unmute voice alerts
- `[1] - [5]` : Simulate step execution (useful for demonstrating skip/out-of-order detection during presentations)

---

### 6. Running the Streamlit Mission Control Dashboard

```bash
streamlit run dashboard.py
```

**Dashboard Features:**
- **Live Experiment Monitor**: Real-time video with cyber-HUD landmark overlays, active step telemetry, visual progress bar, and protocol checklist.
- **Fast Sequence Simulation**: Buttons to simulate valid steps, skipped steps (e.g. jumping to centrifuge), and trigger offline voice alerts.
- **Session Audit Logs**: View timeline of past runs, compliance rate %, and export JSON/CSV audit logs.
- **Model Training Hub**: Inspect dataset distribution and trigger retraining with one click.

---

## ⚙️ Customizing Experiment Sequences

All experiment workflows are defined in `sequence_config.json`. You can easily redefine or add steps without modifying code:

```json
{
  "experiment_name": "ISRO BAS On-board Biological Sample Handling",
  "dwell_frames_threshold": 8,
  "confidence_threshold": 0.55,
  "steps": [
    {
      "id": "pick_sample_vial",
      "name": "Step 1: Pick Sample Vial",
      "expected_order": 1,
      "is_transitional": false
    },
    {
      "id": "pipette_reagent",
      "name": "Step 2: Pipette Reagent",
      "expected_order": 2,
      "is_transitional": false
    }
  ]
}
```

---

## 📊 Structured JSON Audit Log Format

Every run produces a timestamped JSON file in `logs/session_YYYYMMDD_HHMMSS.json`:

```json
{
  "metadata": {
    "session_id": "session_20260825_091500",
    "experiment_name": "ISRO BAS Experiment Session",
    "start_time": "2026-08-25T09:15:00.123456",
    "duration_seconds": 45.2,
    "valid_steps_completed": 5,
    "sequence_violations": 0,
    "compliance_rate_percent": 100.0,
    "status": "COMPLETED"
  },
  "events": [
    {
      "event_id": 1,
      "timestamp": "2026-08-25T09:15:05.321000",
      "elapsed_seconds": 5.2,
      "event_type": "STEP_CONFIRMED",
      "step_id": "pick_sample_vial",
      "step_name": "Step 1: Pick Sample Vial",
      "confidence": 0.94,
      "status": "VALID",
      "message": "Valid execution: Step 1: Pick Sample Vial"
    }
  ]
}
```

---

## 🛡️ Edge & Offline Guarantees

- **Zero Cloud Calls**: No telemetry, no external APIs, fully functional in Faraday cages and air-gapped space modules.
- **CPU Optimized**: MediaPipe Holistic + lightweight Random Forest runs smoothly at 25-30+ FPS on standard dual-core/quad-core laptop CPUs.
- **Asynchronous Audio**: Voice alerts run on an isolated background thread so speech synthesis never drops video frames.
