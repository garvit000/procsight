"""
Video Capture and Storage Module for On-board BAS Experiments.
Handles webcam streaming, video file ingestion, frame preprocessing,
real-time FPS measurement, and local video session recording.
"""

import os
import cv2
import time
import numpy as np
from datetime import datetime
from typing import Optional, Tuple, Union


class VideoStream:
    """
    Manages video input capture (webcam or file) and optional local recording.
    """

    def __init__(
        self,
        src: Union[int, str] = 0,
        target_width: int = 640,
        target_height: int = 480,
        record_output: bool = False,
        record_dir: str = "recordings",
    ):
        self.src = src
        self.target_width = target_width
        self.target_height = target_height
        self.record_output = record_output
        self.record_dir = record_dir

        self.cap: Optional[cv2.VideoCapture] = None
        self.writer: Optional[cv2.VideoWriter] = None
        self.record_filepath: Optional[str] = None

        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0.0
        self._last_fps_time = time.time()
        self._fps_frames = 0
        self.is_opened = False

        self._initialize_capture()
        if self.record_output:
            self._initialize_recorder()

    def _initialize_capture(self) -> bool:
        """Initialize OpenCV capture from camera index or file path."""
        try:
            self.cap = cv2.VideoCapture(self.src)
            if self.cap.isOpened():
                self.is_opened = True
                # Try setting camera dimensions if src is integer camera index
                if isinstance(self.src, int):
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
                return True
        except Exception as e:
            print(f"[Capture Warning] Failed to open capture source {self.src}: {e}")

        self.is_opened = False
        print(f"[Capture] Camera/Video source {self.src} not available. Using synthetic frame generator.")
        return False

    def _initialize_recorder(self) -> None:
        """Initialize local MP4 video writer."""
        os.makedirs(self.record_dir, exist_ok=True)
        session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.record_filepath = os.path.join(self.record_dir, f"session_{session_ts}.mp4")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(
            self.record_filepath, fourcc, 20.0, (self.target_width, self.target_height)
        )
        print(f"[Capture] Local recording enabled -> {self.record_filepath}")

    def read_frame(self) -> Tuple[bool, np.ndarray]:
        """
        Read and preprocess next frame.
        Returns: (success_bool, frame_bgr)
        """
        self.frame_count += 1
        self._fps_frames += 1

        # Calculate rolling FPS
        now = time.time()
        if now - self._last_fps_time >= 1.0:
            self.fps = round(self._fps_frames / (now - self._last_fps_time), 1)
            self._fps_frames = 0
            self._last_fps_time = now

        if self.is_opened and self.cap is not None:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                # Resize to standard target dimensions
                frame = cv2.resize(frame, (self.target_width, self.target_height))
                return True, frame
            elif isinstance(self.src, str):
                # If end of video file, loop video for continuous testing
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    frame = cv2.resize(frame, (self.target_width, self.target_height))
                    return True, frame

        # Fallback Synthetic test pattern if no physical camera or video file
        frame = self._generate_synthetic_frame()
        return True, frame

    def _generate_synthetic_frame(self) -> np.ndarray:
        """Generates a dynamic mock frame with moving simulated astronaut/hands for testing."""
        frame = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)

        # Background grid (Space station lab aesthetic)
        cv2.rectangle(frame, (0, 0), (self.target_width, self.target_height), (20, 22, 28), -1)
        for y in range(0, self.target_height, 40):
            cv2.line(frame, (0, y), (self.target_width, y), (30, 35, 45), 1)
        for x in range(0, self.target_width, 40):
            cv2.line(frame, (x, 0), (x, self.target_height), (30, 35, 45), 1)

        # Draw a simulated workbench & glovebox
        cv2.rectangle(frame, (80, 300), (self.target_width - 80, 440), (45, 55, 70), -1)
        cv2.rectangle(frame, (80, 300), (self.target_width - 80, 440), (0, 180, 255), 2)
        cv2.putText(frame, "ISRO BAS WORKBENCH (SIMULATED)", (100, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 200, 220), 1)

        # Simulated operator hands moving in a periodic motion
        t = time.time() * 2.0
        hand_x = int(self.target_width / 2 + 100 * np.sin(t))
        hand_y = int(240 + 40 * np.cos(t * 1.5))

        # Draw simulated hands
        cv2.circle(frame, (hand_x, hand_y), 24, (0, 220, 120), -1)
        cv2.circle(frame, (self.target_width - hand_x, hand_y), 24, (0, 220, 120), -1)

        cv2.putText(
            frame,
            f"FRAME: {self.frame_count:05d} | FPS: {self.fps} | CAM: SYNTHETIC",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 200),
            1,
        )
        return frame

    def record_frame(self, frame: np.ndarray) -> None:
        """Save frame to local video file if recorder is active."""
        if self.writer is not None:
            if frame.shape[:2] != (self.target_height, self.target_width):
                frame = cv2.resize(frame, (self.target_width, self.target_height))
            self.writer.write(frame)

    def release(self) -> Optional[str]:
        """Release capture and video writer resources."""
        if self.cap is not None:
            self.cap.release()
        if self.writer is not None:
            self.writer.release()
            print(f"[Capture] Video recording saved to: {self.record_filepath}")
            return self.record_filepath
        return None
