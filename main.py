"""
Main Real-time Execution Pipeline for On-board BAS Experiments.
Wires video capture, MediaPipe perception, ML step classification,
sequence state validation, offline voice alerts, and JSON logging.
"""

import os
import warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
warnings.filterwarnings("ignore")

import cv2
import time
import argparse
import numpy as np

from capture import VideoStream
from perception import LandmarkExtractor
from classifier import StepClassifier
from sequence_validator import SequenceValidator
from alerts import VoiceAlertSystem
from logger import ExperimentLogger


def run_pipeline(
    camera_src=0,
    model_path="models/step_classifier.pkl",
    config_path="sequence_config.json",
    record_video=False,
    enable_voice=True,
):
    print("=" * 70)
    print(" ISRO BAS On-board Experiment Assistant - Real-time System")
    print("=" * 70)

    # Initialize Modules
    stream = VideoStream(src=camera_src, target_width=640, target_height=480, record_output=record_video)
    extractor = LandmarkExtractor()
    classifier = StepClassifier(model_path=model_path, config_path=config_path)
    validator = SequenceValidator(config_path=config_path)
    alerts = VoiceAlertSystem(enabled=enable_voice)
    logger = ExperimentLogger(experiment_name="ISRO BAS Experiment Session")

    logger.log_event(
        event_type="SESSION_START",
        step_id="idle",
        step_name="Session Initialized",
        status="INFO",
        message="System started in real-time monitor mode.",
    )

    if enable_voice:
        alerts.speak("System initialized. Experiment protocol active.")

    print("\n[Controls]:")
    print("  [q / ESC] : Exit session & write structured JSON log")
    print("  [r]       : Reset experiment sequence to Step 1")
    print("  [m]       : Toggle voice alerts on/off (Mute)")
    print("  [1 - 5]   : Simulate step detection for testing validator state machine")
    print("=" * 70)

    frame_idx = 0
    active_alert_banner = ""
    alert_banner_expire = 0

    try:
        while True:
            ret, frame = stream.read_frame()
            if not ret or frame is None:
                break

            frame_idx += 1
            now = time.time()

            # 1. Perception: Extract Landmarks
            landmark_res = extractor.process_frame(frame)

            # 2. Classification: Sliding Window Inference
            classifier.add_frame(landmark_res.feature_vector)
            predicted_step, confidence, proba_dict = classifier.predict(landmark_res.summary)

            # Check for simulated key overrides (for testing)
            key = cv2.waitKey(1) & 0xFF
            if ord("1") <= key <= ord("5"):
                sim_steps = [s["id"] for s in validator.ordered_protocol_steps]
                sim_idx = key - ord("1")
                if sim_idx < len(sim_steps):
                    predicted_step = sim_steps[sim_idx]
                    confidence = 0.99
                    print(f"[Simulated Key Trigger] -> {predicted_step}")

            # 3. Sequence Validation
            val_res = validator.update(predicted_step, confidence, frame_idx=frame_idx)

            # 4. Trigger Alerts & Audio
            if val_res.is_step_transition and val_res.alert_prompt:
                if val_res.is_violation:
                    alerts.trigger_violation_alert(
                        val_res.status,
                        {
                            "skipped_step": ", ".join(val_res.skipped_steps) if val_res.skipped_steps else "",
                            "expected_step": val_res.expected_step_name,
                            "detected_step": val_res.current_step_name,
                            "message": val_res.alert_prompt,
                        },
                    )
                elif val_res.status in ("VALID", "SEQUENCE_COMPLETED"):
                    alerts.speak(val_res.alert_prompt)

                active_alert_banner = val_res.alert_prompt
                alert_banner_expire = now + 4.0

            # 5. Log Structured JSON Event
            if val_res.is_step_transition:
                logger.log_event(
                    event_type="STEP_CONFIRMED" if not val_res.is_violation else "VIOLATION",
                    step_id=val_res.current_step,
                    step_name=val_res.current_step_name,
                    expected_step_id=val_res.expected_step,
                    expected_step_name=val_res.expected_step_name,
                    confidence=val_res.confidence,
                    status=val_res.status,
                    message=val_res.message,
                    frame_idx=frame_idx,
                    metadata={"progress_percent": val_res.progress_percent},
                )

            # 6. Render Futuristic HUD Visuals
            display = extractor.draw_hud_overlay(frame.copy(), landmark_res)
            _render_hud(display, val_res, stream.fps, alerts.enabled, active_alert_banner, alert_banner_expire)

            # Save recording frame if enabled
            if stream.record_output:
                stream.record_frame(display)

            cv2.imshow("ISRO BAS Experiment Assistant", display)

            # Handle Keyboard inputs
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                validator.reset()
                classifier.reset_buffer()
                alerts.speak("Experiment sequence reset.")
                print("[Main] Sequence reset.")
            elif key == ord("m"):
                alerts.set_enabled(not alerts.enabled)
                status_str = "ENABLED" if alerts.enabled else "MUTED"
                print(f"[Main] Voice alerts {status_str}")

    except KeyboardInterrupt:
        pass
    finally:
        log_path = logger.close()
        rec_path = stream.release()
        extractor.close()
        alerts.shutdown()
        cv2.destroyAllWindows()

        print("\n" + "=" * 70)
        print(f"[Session Complete]")
        print(f" -> Audit Log: {log_path}")
        if rec_path:
            print(f" -> Video Recording: {rec_path}")
        print("=" * 70)


def _render_hud(frame, val_res, fps, voice_enabled, alert_banner, alert_expire):
    """Draw high-tech aerospace HUD overlay."""
    h, w, _ = frame.shape

    # Color definitions
    COLOR_BG = (15, 20, 28)
    COLOR_CYAN = (240, 220, 0)
    COLOR_GREEN = (50, 220, 50)
    COLOR_AMBER = (0, 180, 255)
    COLOR_RED = (40, 40, 240)
    COLOR_WHITE = (240, 240, 240)
    COLOR_GRAY = (140, 150, 160)

    # 1. Top Status Banner (Current Active Step)
    status_color = COLOR_GREEN if val_res.status == "VALID" else (COLOR_RED if val_res.is_violation else COLOR_AMBER)
    cv2.rectangle(frame, (0, 0), (w, 65), COLOR_BG, -1)
    cv2.line(frame, (0, 65), (w, 65), status_color, 2)

    # Current Step Title
    cv2.putText(frame, "CURRENT ACTIVITY:", (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_GRAY, 1)
    cv2.putText(frame, val_res.current_step_name.upper(), (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2)

    # Confidence Pill
    conf_pct = int(val_res.confidence * 100)
    cv2.putText(frame, f"CONF: {conf_pct}%", (360, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_CYAN, 1)

    # Next Expected Step
    cv2.putText(frame, "NEXT EXPECTED:", (480, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_GRAY, 1)
    cv2.putText(frame, val_res.expected_step_name, (480, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1)

    # 2. Bottom Progress Bar & Violation Banner
    cv2.rectangle(frame, (0, h - 50), (w, h), COLOR_BG, -1)
    cv2.line(frame, (0, h - 50), (w, h - 50), (40, 50, 65), 1)

    # Progress bar fill
    prog_w = int((val_res.progress_percent / 100.0) * w)
    cv2.rectangle(frame, (0, h - 6), (prog_w, h), COLOR_GREEN, -1)

    # Bottom status / Alert banner
    now = time.time()
    if alert_banner and now < alert_expire:
        banner_color = COLOR_RED if val_res.is_violation else COLOR_CYAN
        cv2.putText(frame, f">> {alert_banner}", (15, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, banner_color, 2)
    else:
        status_msg = f"STATUS: [{val_res.status}] | PROGRESS: {val_res.progress_percent:.0f}%"
        cv2.putText(frame, status_msg, (15, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_WHITE, 1)

    # Telemetry info (FPS + Voice status)
    voice_icon = "VOICE: ON" if voice_enabled else "VOICE: OFF"
    cv2.putText(frame, f"FPS: {fps} | {voice_icon}", (w - 170, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_GRAY, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ISRO BAS Experiment Assistant")
    parser.add_argument("--camera", default=0, help="Camera index (0) or path to video file")
    parser.add_argument("--model", type=str, default="models/step_classifier.pkl", help="Model weights path")
    parser.add_argument("--config", type=str, default="sequence_config.json", help="Sequence config JSON")
    parser.add_argument("--record", action="store_true", help="Record session video locally")
    parser.add_argument("--no-voice", action="store_true", help="Disable voice alerts")

    args = parser.parse_args()

    # Cast camera index to int if numeric
    cam_src = int(args.camera) if str(args.camera).isdigit() else args.camera

    run_pipeline(
        camera_src=cam_src,
        model_path=args.model,
        config_path=args.config,
        record_video=args.record,
        enable_voice=not args.no_voice,
    )
