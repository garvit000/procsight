"""
Landmark-based Activity Step Classifier for On-board BAS Experiments.
Maintains a sliding temporal window, computes aggregated kinematic features,
and predicts the active experiment step using a lightweight scikit-learn model.
Includes a graceful heuristic fallback when no trained model weights exist yet.
"""

import os
import joblib
import numpy as np
from collections import deque
from typing import Tuple, Dict, Any, List, Optional


class StepClassifier:
    """
    Sliding-window temporal classifier for experiment activity steps.
    """

    def __init__(
        self,
        model_path: str = "models/step_classifier.pkl",
        window_size: int = 30,
        confidence_threshold: float = 0.50,
        config_path: str = "sequence_config.json",
    ):
        self.model_path = model_path
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold
        self.config_path = config_path

        self.buffer = deque(maxlen=window_size)
        self.model_data: Optional[Dict[str, Any]] = None
        self.model = None
        self.classes: List[str] = []
        self.is_trained = False

        self._load_config_steps()
        self.load_model()

    def _load_config_steps(self) -> None:
        """Load default step list from sequence config."""
        import json
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                    self.classes = [s["id"] for s in cfg.get("steps", [])]
            except Exception:
                pass
        if not self.classes:
            self.classes = [
                "idle",
                "pick_sample_vial",
                "pipette_reagent",
                "vortex_mix",
                "insert_centrifuge",
                "secure_latch",
            ]

    def load_model(self, path: Optional[str] = None) -> bool:
        """
        Load trained model bundle from disk.
        """
        target_path = path or self.model_path
        if os.path.exists(target_path):
            try:
                bundle = joblib.load(target_path)
                self.model = bundle["model"]
                self.classes = bundle.get("classes", self.classes)
                self.window_size = bundle.get("window_size", self.window_size)
                self.buffer = deque(maxlen=self.window_size)
                self.is_trained = True
                print(f"[Classifier] Loaded model from {target_path} with {len(self.classes)} classes.")
                return True
            except Exception as e:
                print(f"[Classifier Warning] Could not load model: {e}")

        print("[Classifier] No pre-trained model found. Running in Heuristic Fallback Mode.")
        self.is_trained = False
        return False

    @staticmethod
    def extract_temporal_features(window_array: np.ndarray) -> np.ndarray:
        """
        Compute statistical and kinematic features over a temporal window of frames.
        Shape of window_array: (num_frames, num_raw_features)
        Returns: 1D feature vector combining mean, std, min, max, velocity, acceleration.
        """
        if len(window_array) == 0:
            return np.zeros(1, dtype=np.float32)

        mean_feat = np.mean(window_array, axis=0)
        std_feat = np.std(window_array, axis=0)
        min_feat = np.min(window_array, axis=0)
        max_feat = np.max(window_array, axis=0)

        # Velocity / Displacement (difference between end and start of window)
        if len(window_array) > 1:
            velocity_feat = window_array[-1] - window_array[0]
            # Average frame-to-frame jitter/motion energy
            diffs = np.diff(window_array, axis=0)
            motion_energy = np.mean(np.abs(diffs), axis=0)
        else:
            velocity_feat = np.zeros_like(mean_feat)
            motion_energy = np.zeros_like(mean_feat)

        return np.concatenate([
            mean_feat,
            std_feat,
            min_feat,
            max_feat,
            velocity_feat,
            motion_energy,
        ]).astype(np.float32)

    def add_frame(self, landmark_vector: np.ndarray) -> None:
        """
        Push a single frame landmark vector to the sliding window buffer.
        """
        self.buffer.append(landmark_vector)

    def predict(
        self, summary_metrics: Optional[Dict[str, float]] = None
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict the active step from the current window buffer.
        Returns: (predicted_step_id, confidence_score, probabilities_dict)
        """
        if len(self.buffer) < 5:
            # Not enough frames yet
            return "idle", 1.0, {"idle": 1.0}

        window_arr = np.array(list(self.buffer))

        if self.is_trained and self.model is not None:
            try:
                features = self.extract_temporal_features(window_arr).reshape(1, -1)
                probabilities = self.model.predict_proba(features)[0]
                best_idx = int(np.argmax(probabilities))
                best_conf = float(probabilities[best_idx])
                best_class = str(self.classes[best_idx])

                proba_dict = {
                    cls_name: round(float(p), 3)
                    for cls_name, p in zip(self.classes, probabilities)
                }

                if best_conf < self.confidence_threshold:
                    return "idle", round(best_conf, 3), proba_dict

                return best_class, round(best_conf, 3), proba_dict
            except Exception as e:
                print(f"[Classifier Prediction Error] {e}")

        # Fallback to Heuristic Mode based on landmark summary kinematics
        return self._heuristic_predict(window_arr, summary_metrics)

    def _heuristic_predict(
        self, window_arr: np.ndarray, summary: Optional[Dict[str, float]] = None
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Rule-based motion heuristic for zero-shot testing before model training.
        Uses hand height, velocity, and dual-hand proximity.
        """
        summary = summary or {}
        hands_active = summary.get("hands_active", 0)
        l_height = summary.get("left_wrist_height", 0.0)
        r_height = summary.get("right_wrist_height", 0.0)
        hand_dist = summary.get("hand_distance", 0.5)

        # Compute overall motion variance in recent frames
        motion_var = float(np.mean(np.var(window_arr, axis=0)))

        # Default distribution
        proba = {c: 0.05 for c in self.classes}

        if hands_active == 0 and motion_var < 0.005:
            predicted = "idle"
            conf = 0.90
        elif motion_var > 0.08:
            # Rapid movement -> vortex mix
            predicted = "vortex_mix"
            conf = 0.75
        elif (l_height > 0.2 or r_height > 0.2) and hand_dist < 0.25:
            # Hands together up high -> Pipetting
            predicted = "pipette_reagent"
            conf = 0.70
        elif (l_height > 0.1 or r_height > 0.1) and hand_dist >= 0.25:
            # One hand reaching -> picking sample vial
            predicted = "pick_sample_vial"
            conf = 0.65
        elif r_height < -0.1 or l_height < -0.1:
            # Hand low down -> Centrifuge insert / latch
            predicted = "insert_centrifuge"
            conf = 0.60
        else:
            predicted = "idle"
            conf = 0.60

        proba[predicted] = conf
        # Normalize proba
        total_p = sum(proba.values())
        proba = {k: round(v / total_p, 3) for k, v in proba.items()}

        return predicted, conf, proba

    def reset_buffer(self) -> None:
        """Clear temporal window."""
        self.buffer.clear()
