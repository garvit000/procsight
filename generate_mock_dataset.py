"""
Synthetic Dataset Generator for ISRO BAS Experiments.
Generates simulated video clips for each experiment step in ./data/<step_name>/
to enable instantaneous testing, automated validation, and offline classifier training.
"""

import os
import cv2
import json
import numpy as np


def create_mock_clip(filepath: str, step_id: str, num_frames: int = 60, width: int = 640, height: int = 480):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(filepath, fourcc, 20.0, (width, height))

    # Center coords
    cx, cy = width // 2, height // 2

    for f in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Background space lab tint
        cv2.rectangle(frame, (0, 0), (width, height), (22, 26, 35), -1)

        # Workbench
        cv2.rectangle(frame, (60, 320), (width - 60, height - 30), (40, 50, 65), -1)

        # Head / Shoulders (Simulated astronaut torso)
        cv2.circle(frame, (cx, 160), 45, (220, 200, 180), -1)  # Head
        cv2.ellipse(frame, (cx, 270), (100, 60), 0, 0, 180, (50, 100, 200), -1)  # Torso

        t = f / 20.0

        # Step-specific simulated hand trajectory
        if step_id == "idle":
            lh_x, lh_y = cx - 90, 310
            rh_x, rh_y = cx + 90, 310
        elif step_id == "pick_sample_vial":
            # Hand reaches to right storage rack
            reach = np.sin(t * 2.0)
            lh_x, lh_y = cx - 80, 310
            rh_x, rh_y = int(cx + 80 + reach * 120), int(290 - reach * 50)
            cv2.rectangle(frame, (width - 120, 260), (width - 60, 330), (0, 180, 255), 2)  # Rack
        elif step_id == "pipette_reagent":
            # Both hands together at center, micro up/down movement
            jitter = np.sin(t * 6.0) * 10
            lh_x, lh_y = int(cx - 25), int(250 + jitter)
            rh_x, rh_y = int(cx + 25), int(245 - jitter)
            cv2.line(frame, (cx + 20, 210), (cx + 20, 260), (255, 255, 255), 3)  # Pipette
        elif step_id == "vortex_mix":
            # Rapid high-frequency vibration
            vib_x = int(np.sin(t * 25.0) * 18)
            vib_y = int(np.cos(t * 25.0) * 18)
            lh_x, lh_y = cx - 80, 310
            rh_x, rh_y = int(cx + 40 + vib_x), int(280 + vib_y)
            cv2.circle(frame, (cx + 40, 290), 30, (80, 80, 120), -1)  # Vortexer
        elif step_id == "insert_centrifuge":
            # Downward motion to center-left chamber
            arc = np.sin(t * 2.5)
            lh_x, lh_y = int(cx - 60 + arc * 30), int(300 + arc * 40)
            rh_x, rh_y = cx + 80, 310
            cv2.circle(frame, (cx - 50, 340), 40, (100, 100, 100), 2)  # Centrifuge rotor
        elif step_id == "secure_latch":
            # Two hands closing latch from top down
            latch_y = int(240 + np.sin(t * 3.0) * 40)
            lh_x, lh_y = cx - 40, latch_y
            rh_x, rh_y = cx + 40, latch_y
        else:
            lh_x, lh_y = cx - 60, 300
            rh_x, rh_y = cx + 60, 300

        # Draw left and right hands
        cv2.circle(frame, (lh_x, lh_y), 20, (230, 190, 160), -1)
        cv2.circle(frame, (rh_x, rh_y), 20, (230, 190, 160), -1)

        # Annotations
        cv2.putText(
            frame,
            f"SYNTHETIC CLIP: {step_id.upper()}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 200),
            1,
        )
        out.write(frame)

    out.release()
    print(f"[Synthetic Generator] Generated: {filepath}")


def generate_all_mock_clips(base_dir: str = "data", clips_per_step: int = 3):
    steps = [
        "idle",
        "pick_sample_vial",
        "pipette_reagent",
        "vortex_mix",
        "insert_centrifuge",
        "secure_latch",
    ]

    print("=" * 65)
    print(" Generating Synthetic Dataset for Instant Offline Testing")
    print("=" * 65)

    for step in steps:
        for i in range(1, clips_per_step + 1):
            clip_path = os.path.join(base_dir, step, f"clip_{i:03d}.mp4")
            create_mock_clip(clip_path, step_id=step, num_frames=60)

    print("\n[Synthetic Generator] Done! Generated dataset in ./data/")


if __name__ == "__main__":
    generate_all_mock_clips()
