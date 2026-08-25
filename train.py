"""
Training Pipeline for On-board BAS Activity Step Classifier.
Scans labeled video clips organized in subfolders at ./data/<step_name>/*.mp4,
extracts MediaPipe keypoints, builds sliding window feature sets,
trains a scikit-learn classifier, evaluates performance, and saves model weights.
"""

import os
import sys
import glob
import time
import argparse
import joblib
import cv2
import numpy as np
from datetime import datetime
from typing import List, Tuple, Dict, Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from perception import LandmarkExtractor
from classifier import StepClassifier


def extract_features_from_video(
    video_path: str,
    extractor: LandmarkExtractor,
    window_size: int = 30,
    stride: int = 5,
) -> List[np.ndarray]:
    """
    Process a video file, extract landmarks per frame, and generate sliding window feature vectors.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Train Warning] Could not open video: {video_path}")
        return []

    landmark_frames = []
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        result = extractor.process_frame(frame)
        landmark_frames.append(result.feature_vector)

    cap.release()

    if len(landmark_frames) < window_size:
        # If video is shorter than window, pad with last frame
        if len(landmark_frames) == 0:
            return []
        while len(landmark_frames) < window_size:
            landmark_frames.append(landmark_frames[-1])

    # Slide window across frame sequence
    samples = []
    for start_idx in range(0, len(landmark_frames) - window_size + 1, stride):
        window = np.array(landmark_frames[start_idx : start_idx + window_size])
        feat = StepClassifier.extract_temporal_features(window)
        samples.append(feat)

    return samples


def load_dataset(
    data_dir: str,
    window_size: int = 30,
    stride: int = 5,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Traverse data directory structure: ./data/<step_name>/clip_*.mp4
    Returns: (X, y, class_names)
    """
    if not os.path.exists(data_dir):
        print(f"[Train Error] Data directory '{data_dir}' does not exist.")
        return np.array([]), np.array([]), []

    extractor = LandmarkExtractor()
    step_folders = [
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith(".")
    ]

    step_folders.sort()
    if not step_folders:
        print(f"[Train Warning] No step subfolders found in {data_dir}.")
        return np.array([]), np.array([]), []

    print(f"[Train] Discovered {len(step_folders)} step classes: {step_folders}")

    X_list = []
    y_list = []

    for step_name in step_folders:
        folder_path = os.path.join(data_dir, step_name)
        video_files = []
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
            video_files.extend(glob.glob(os.path.join(folder_path, ext)))

        print(f" -> Processing class '{step_name}' ({len(video_files)} video clips)...")

        class_samples_count = 0
        for vid_path in video_files:
            features = extract_features_from_video(
                vid_path, extractor, window_size=window_size, stride=stride
            )
            for feat in features:
                X_list.append(feat)
                y_list.append(step_name)
                class_samples_count += 1

        print(f"    Extracted {class_samples_count} window samples for '{step_name}'.")

    extractor.close()

    if len(X_list) == 0:
        return np.array([]), np.array([]), step_folders

    return np.array(X_list, dtype=np.float32), np.array(y_list), step_folders


def train_model(
    data_dir: str = "data",
    model_output: str = "models/step_classifier.pkl",
    window_size: int = 30,
    stride: int = 5,
    test_size: float = 0.2,
    n_estimators: int = 120,
) -> bool:
    """
    Train and save the random forest step classifier.
    """
    print("=" * 65)
    print(" ISRO BAS Activity Step Classifier - Training Pipeline")
    print("=" * 65)

    start_t = time.time()
    X, y, classes = load_dataset(data_dir, window_size=window_size, stride=stride)

    if len(X) == 0:
        print("\n[Train Notice] No training data found.")
        print(f"Please place labeled MP4 clips into: {data_dir}/<step_name>/clip_*.mp4")
        print("Tip: You can use `python record_data.py` to record clips directly from webcam.")
        return False

    print(f"\n[Train] Total dataset size: {X.shape[0]} samples, {X.shape[1]} feature dimensions.")

    # Split dataset
    stratify = y if len(np.unique(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    print(f"[Train] Training set: {len(X_train)} samples | Test set: {len(X_test)} samples")
    print(f"[Train] Fitting RandomForestClassifier ({n_estimators} trees)...")

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=15,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[Train] Test Set Accuracy: {acc * 100:.2f}%")
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Cross-validation if enough data
    if len(X) >= 20:
        cv_scores = cross_val_score(clf, X, y, cv=min(5, len(np.unique(y))), scoring="accuracy")
        print(f"[Train] 5-Fold Cross-Validation Accuracy: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")

    # Save model bundle
    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    bundle = {
        "model": clf,
        "classes": list(np.unique(y)),
        "window_size": window_size,
        "feature_dim": X.shape[1],
        "created_at": datetime.now().isoformat(),
        "accuracy": float(acc),
    }

    joblib.dump(bundle, model_output)
    elapsed = round(time.time() - start_t, 2)
    print(f"\n[Train Success] Model saved to: {model_output} (Elapsed: {elapsed}s)")
    print("=" * 65)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ISRO BAS Activity Step Classifier")
    parser.add_argument("--data_dir", type=str, default="data", help="Directory containing labeled step folders")
    parser.add_argument("--output", type=str, default="models/step_classifier.pkl", help="Output path for trained model pkl")
    parser.add_argument("--window_size", type=int, default=30, help="Sliding window size in frames")
    parser.add_argument("--stride", type=int, default=5, help="Window stride for feature extraction")
    parser.add_argument("--estimators", type=int, default=120, help="Number of trees in RandomForest")

    args = parser.parse_args()
    train_model(
        data_dir=args.data_dir,
        model_output=args.output,
        window_size=args.window_size,
        stride=args.stride,
        n_estimators=args.estimators,
    )
