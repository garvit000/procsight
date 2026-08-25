"""
Interactive Data Collection Tool for On-board BAS Experiments.
Enables rapid recording of labeled video clips for each experiment step,
featuring visual countdowns, on-screen keypoint alignment, and automatic clip indexing.
"""

import os
import sys
import cv2
import time
import json
import argparse
from datetime import datetime

from capture import VideoStream
from perception import LandmarkExtractor


def load_steps(config_path: str = "sequence_config.json"):
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
            return [s["id"] for s in cfg.get("steps", [])]
    return [
        "idle",
        "pick_sample_vial",
        "pipette_reagent",
        "vortex_mix",
        "insert_centrifuge",
        "secure_latch",
    ]


def get_next_clip_path(data_dir: str, step_name: str) -> str:
    step_dir = os.path.join(data_dir, step_name)
    os.makedirs(step_dir, exist_ok=True)
    existing = [f for f in os.listdir(step_dir) if f.startswith("clip_") and f.endswith(".mp4")]
    idx = len(existing) + 1
    return os.path.join(step_dir, f"clip_{idx:03d}.mp4")


def record_interactive(
    camera_index: int = 0,
    data_dir: str = "data",
    clip_duration_sec: float = 4.0,
    config_path: str = "sequence_config.json",
):
    steps = load_steps(config_path)
    selected_step_idx = 0

    stream = VideoStream(src=camera_index, target_width=640, target_height=480)
    extractor = LandmarkExtractor()

    print("=" * 65)
    print(" ISRO BAS Video Clip Data Recorder")
    print("=" * 65)
    print(" Controls:")
    print("   [SPACE] : Start 3-sec countdown & record clip")
    print("   [TAB / n] : Select NEXT step class")
    print("   [p]     : Select PREVIOUS step class")
    print("   [q / ESC]: Quit recorder")
    print("=" * 65)

    is_recording = False
    countdown_start = 0
    recording_start = 0
    writer = None
    saved_clip_path = ""
    countdown_duration = 3.0

    while True:
        ret, frame = stream.read_frame()
        if not ret:
            break

        current_step = steps[selected_step_idx]
        now = time.time()

        # Run perception overlay
        res = extractor.process_frame(frame)
        display_frame = extractor.draw_hud_overlay(frame.copy(), res)

        # Header HUD
        cv2.rectangle(display_frame, (0, 0), (640, 50), (15, 20, 30), -1)
        cv2.putText(
            display_frame,
            f"TARGET CLASS: [{selected_step_idx + 1}/{len(steps)}] {current_step.upper()}",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

        # Handle Countdown State
        if countdown_start > 0:
            elapsed_cd = now - countdown_start
            remaining_cd = countdown_duration - elapsed_cd
            if remaining_cd > 0:
                cd_text = str(int(np.ceil(remaining_cd)))
                cv2.putText(
                    display_frame,
                    cd_text,
                    (280, 260),
                    cv2.FONT_HERSHEY_DUPLEX,
                    4.0,
                    (0, 255, 255),
                    5,
                )
                cv2.putText(
                    display_frame,
                    "GET READY...",
                    (220, 320),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (200, 200, 200),
                    2,
                )
            else:
                # Start recording
                countdown_start = 0
                is_recording = True
                recording_start = time.time()
                saved_clip_path = get_next_clip_path(data_dir, current_step)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(saved_clip_path, fourcc, 20.0, (640, 480))
                print(f"[Record] Started recording -> {saved_clip_path}")

        # Handle Active Recording State
        if is_recording and writer is not None:
            writer.write(frame)
            rec_elapsed = now - recording_start
            remaining_rec = clip_duration_sec - rec_elapsed

            # Recording indicator HUD
            cv2.circle(display_frame, (600, 25), 10, (0, 0, 255), -1)
            cv2.putText(
                display_frame,
                f"REC {rec_elapsed:.1f}s / {clip_duration_sec:.1f}s",
                (450, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

            # Visual progress bar at bottom
            bar_w = int((rec_elapsed / clip_duration_sec) * 640)
            cv2.rectangle(display_frame, (0, 470), (bar_w, 480), (0, 0, 255), -1)

            if rec_elapsed >= clip_duration_sec:
                # Finished recording
                is_recording = False
                writer.release()
                writer = None
                print(f"[Record Success] Saved: {saved_clip_path}")

        # Instruction footer
        if not is_recording and countdown_start == 0:
            cv2.rectangle(display_frame, (0, 445), (640, 480), (20, 25, 35), -1)
            cv2.putText(
                display_frame,
                "Press [SPACE] to record | [N] next step | [Q] quit",
                (100, 468),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 200, 220),
                1,
            )

        cv2.imshow("ISRO BAS Dataset Recorder", display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break
        elif key == ord(" ") and not is_recording and countdown_start == 0:
            countdown_start = time.time()
        elif key in (ord("n"), 9):  # 'n' or TAB
            selected_step_idx = (selected_step_idx + 1) % len(steps)
        elif key == ord("p"):
            selected_step_idx = (selected_step_idx - 1) % len(steps)

    if writer is not None:
        writer.release()
    stream.release()
    extractor.close()
    cv2.destroyAllWindows()
    print("[Record] Session ended.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record Training Video Clips")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--data_dir", type=str, default="data", help="Output directory")
    parser.add_argument("--duration", type=float, default=4.0, help="Clip length in seconds")
    parser.add_argument("--config", type=str, default="sequence_config.json", help="Sequence config file")

    args = parser.parse_args()
    record_interactive(
        camera_index=args.camera,
        data_dir=args.data_dir,
        clip_duration_sec=args.duration,
        config_path=args.config,
    )
