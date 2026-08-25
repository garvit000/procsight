"""
Perception Module for On-board BAS Experiments.
Extracts normalized upper-body pose and dual-hand keypoints using MediaPipe,
computes scale/translation invariant feature vectors, and renders HUD overlays.
"""

import os
import warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
warnings.filterwarnings("ignore")

import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional, List
from dataclasses import dataclass

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


@dataclass
class LandmarkResult:
    """Container for extracted landmark vectors and raw detection objects."""
    feature_vector: np.ndarray
    pose_landmarks: Any
    left_hand_landmarks: Any
    right_hand_landmarks: Any
    has_pose: bool
    has_left_hand: bool
    has_right_hand: bool
    summary: Dict[str, float]


class LandmarkExtractor:
    """
    Extracts normalized 3D keypoints from video frames using MediaPipe Holistic/Pose+Hands.
    """

    # Selected upper body landmarks for experiment tracking
    # 0: nose, 11: left_shoulder, 12: right_shoulder, 13: left_elbow, 14: right_elbow,
    # 15: left_wrist, 16: right_wrist, 19: left_index, 20: right_index, 23: left_hip, 24: right_hip
    POSE_KEYPOINTS = [0, 11, 12, 13, 14, 15, 16, 19, 20, 23, 24]
    
    POSE_DIM = len(POSE_KEYPOINTS) * 4   # x, y, z, visibility = 44
    HAND_DIM = 21 * 3                    # 21 landmarks * (x, y, z) = 63
    TOTAL_DIM = POSE_DIM + (2 * HAND_DIM) + 2  # 44 + 63 + 63 + 2 (presence flags) = 172

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ):
        self.mp_holistic = None
        self.mp_drawing = None
        self.mp_drawing_styles = None
        self.holistic = None

        if MEDIAPIPE_AVAILABLE:
            try:
                self.mp_holistic = mp.solutions.holistic
                self.mp_drawing = mp.solutions.drawing_utils
                self.mp_drawing_styles = mp.solutions.drawing_styles
                self.holistic = self.mp_holistic.Holistic(
                    static_image_mode=False,
                    model_complexity=model_complexity,
                    smooth_landmarks=True,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
            except Exception as e:
                print(f"[Perception Warning] Could not initialize MediaPipe Holistic: {e}")

    def process_frame(self, frame_bgr: np.ndarray) -> LandmarkResult:
        """
        Process a single BGR frame, extract normalized keypoints, and return structured vector.
        """
        h, w, _ = frame_bgr.shape
        if self.holistic is None:
            # Fallback zero vector if mediapipe not initialized
            return LandmarkResult(
                feature_vector=np.zeros(self.TOTAL_DIM, dtype=np.float32),
                pose_landmarks=None,
                left_hand_landmarks=None,
                right_hand_landmarks=None,
                has_pose=False,
                has_left_hand=False,
                has_right_hand=False,
                summary={"hand_distance": 0.0, "wrist_height": 0.0},
            )

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.holistic.process(frame_rgb)
        frame_rgb.flags.writeable = True

        pose_vec, has_pose, ref_center, ref_scale = self._extract_normalized_pose(results.pose_landmarks)
        left_hand_vec, has_lh = self._extract_normalized_hand(results.left_hand_landmarks, ref_center, ref_scale)
        right_hand_vec, has_rh = self._extract_normalized_hand(results.right_hand_landmarks, ref_center, ref_scale)

        flags_vec = np.array([1.0 if has_lh else 0.0, 1.0 if has_rh else 0.0], dtype=np.float32)

        feature_vector = np.concatenate([pose_vec, left_hand_vec, right_hand_vec, flags_vec]).astype(np.float32)

        # Quick summary metrics for HUD / heuristics
        summary = self._compute_summary(results, ref_center, ref_scale)

        return LandmarkResult(
            feature_vector=feature_vector,
            pose_landmarks=results.pose_landmarks,
            left_hand_landmarks=results.left_hand_landmarks,
            right_hand_landmarks=results.right_hand_landmarks,
            has_pose=has_pose,
            has_left_hand=has_lh,
            has_right_hand=has_rh,
            summary=summary,
        )

    def _extract_normalized_pose(
        self, pose_landmarks
    ) -> Tuple[np.ndarray, bool, Tuple[float, float, float], float]:
        """
        Extract upper body keypoints normalized to torso midpoint and shoulder width.
        """
        if not pose_landmarks or not pose_landmarks.landmark:
            return np.zeros(self.POSE_DIM, dtype=np.float32), False, (0.5, 0.5, 0.0), 1.0

        landmarks = pose_landmarks.landmark

        # Reference center: midpoint of left (11) and right (12) shoulder
        ls = landmarks[11]
        rs = landmarks[12]
        center_x = (ls.x + rs.x) / 2.0
        center_y = (ls.y + rs.y) / 2.0
        center_z = (ls.z + rs.z) / 2.0
        center = (center_x, center_y, center_z)

        # Scale factor: distance between shoulders (bounded to avoid div by zero)
        shoulder_dist = np.sqrt((ls.x - rs.x) ** 2 + (ls.y - rs.y) ** 2 + (ls.z - rs.z) ** 2)
        scale = max(shoulder_dist, 0.05)

        vec = []
        for idx in self.POSE_KEYPOINTS:
            lm = landmarks[idx]
            norm_x = (lm.x - center_x) / scale
            norm_y = (lm.y - center_y) / scale
            norm_z = (lm.z - center_z) / scale
            vec.extend([norm_x, norm_y, norm_z, lm.visibility])

        return np.array(vec, dtype=np.float32), True, center, scale

    def _extract_normalized_hand(
        self, hand_landmarks, ref_center: Tuple[float, float, float], ref_scale: float
    ) -> Tuple[np.ndarray, bool]:
        """
        Extract 21 hand landmarks relative to the wrist (landmark 0) and scaled by palm span.
        """
        if not hand_landmarks or not hand_landmarks.landmark:
            return np.zeros(self.HAND_DIM, dtype=np.float32), False

        landmarks = hand_landmarks.landmark
        wrist = landmarks[0]
        # Middle finger MCP (landmark 9) to measure palm scale
        mcp = landmarks[9]
        hand_scale = np.sqrt((wrist.x - mcp.x) ** 2 + (wrist.y - mcp.y) ** 2 + (wrist.z - mcp.z) ** 2)
        hand_scale = max(hand_scale, 0.02)

        vec = []
        for lm in landmarks:
            # Normalized relative to wrist
            vec.append((lm.x - wrist.x) / hand_scale)
            vec.append((lm.y - wrist.y) / hand_scale)
            vec.append((lm.z - wrist.z) / hand_scale)

        return np.array(vec, dtype=np.float32), True

    def _compute_summary(self, results, center, scale) -> Dict[str, float]:
        """Compute robust geometric metrics for motion kinematics and heuristics."""
        metrics = {
            "hand_distance": 1.0,
            "left_wrist_height": 0.0,
            "right_wrist_height": 0.0,
            "max_hand_elevation": 0.0,
            "hands_active": 0,
            "hand_spread": 0.0,
        }

        # Track hand presence
        lh = results.left_hand_landmarks
        rh = results.right_hand_landmarks

        active_count = 0
        lh_wrist_pos = None
        rh_wrist_pos = None

        if lh and lh.landmark:
            active_count += 1
            w = lh.landmark[0]
            lh_wrist_pos = (w.x, w.y, w.z)
            # Elevation relative to shoulder center (positive = above shoulders)
            metrics["left_wrist_height"] = round(center[1] - w.y, 3)

        if rh and rh.landmark:
            active_count += 1
            w = rh.landmark[0]
            rh_wrist_pos = (w.x, w.y, w.z)
            metrics["right_wrist_height"] = round(center[1] - w.y, 3)

        # Fallback to pose wrist landmarks if hand-specific detector missed
        if results.pose_landmarks and results.pose_landmarks.landmark:
            pl = results.pose_landmarks.landmark
            if lh_wrist_pos is None and len(pl) > 15:
                l_w = pl[15]
                if l_w.visibility > 0.4:
                    active_count += 1
                    lh_wrist_pos = (l_w.x, l_w.y, l_w.z)
                    metrics["left_wrist_height"] = round(center[1] - l_w.y, 3)
            if rh_wrist_pos is None and len(pl) > 16:
                r_w = pl[16]
                if r_w.visibility > 0.4:
                    active_count += 1
                    rh_wrist_pos = (r_w.x, r_w.y, r_w.z)
                    metrics["right_wrist_height"] = round(center[1] - r_w.y, 3)

        metrics["hands_active"] = active_count
        metrics["max_hand_elevation"] = max(metrics["left_wrist_height"], metrics["right_wrist_height"])

        # Calculate distance between hands if both detected
        if lh_wrist_pos and rh_wrist_pos:
            dist = np.sqrt(
                (lh_wrist_pos[0] - rh_wrist_pos[0]) ** 2 +
                (lh_wrist_pos[1] - rh_wrist_pos[1]) ** 2
            )
            metrics["hand_distance"] = round(float(dist), 3)
        elif active_count == 1:
            metrics["hand_distance"] = 0.5  # Single hand active

        return metrics

    def draw_hud_overlay(self, frame_bgr: np.ndarray, result: LandmarkResult) -> np.ndarray:
        """
        Renders a sleek HUD visual overlay with neon joints and landmark connections.
        """
        if not MEDIAPIPE_AVAILABLE or self.mp_drawing is None:
            return frame_bgr

        overlay = frame_bgr.copy()

        # Custom high-tech styling
        hand_landmark_spec = self.mp_drawing.DrawingSpec(color=(0, 255, 200), thickness=2, circle_radius=2)
        hand_conn_spec = self.mp_drawing.DrawingSpec(color=(0, 165, 255), thickness=2)
        pose_landmark_spec = self.mp_drawing.DrawingSpec(color=(255, 200, 0), thickness=2, circle_radius=3)
        pose_conn_spec = self.mp_drawing.DrawingSpec(color=(255, 100, 0), thickness=2)

        # Draw Pose
        if result.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                overlay,
                result.pose_landmarks,
                self.mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=pose_landmark_spec,
                connection_drawing_spec=pose_conn_spec,
            )

        # Draw Left Hand
        if result.left_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                overlay,
                result.left_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=hand_landmark_spec,
                connection_drawing_spec=hand_conn_spec,
            )

        # Draw Right Hand
        if result.right_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                overlay,
                result.right_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=hand_landmark_spec,
                connection_drawing_spec=hand_conn_spec,
            )

        # Blend overlay gently
        cv2.addWeighted(overlay, 0.85, frame_bgr, 0.15, 0, frame_bgr)
        return frame_bgr

    def close(self):
        if self.holistic:
            self.holistic.close()
