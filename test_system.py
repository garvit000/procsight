"""
Automated Test Suite for ISRO BAS Experiment System.
Verifies SequenceValidator state machine, JSON Logger, Perception,
Classifier, and End-to-End pipeline logic.
"""

import os
import json
import time
import numpy as np

from sequence_validator import SequenceValidator
from logger import ExperimentLogger
from perception import LandmarkExtractor
from classifier import StepClassifier
from capture import VideoStream


def test_sequence_validator():
    print("Testing SequenceValidator state machine...")
    val = SequenceValidator()
    val.reset()

    # Step 1: Pick sample vial (must dwell for threshold frames)
    for _ in range(val.dwell_threshold):
        res = val.update("pick_sample_vial", 0.92)

    assert res.status == "VALID", f"Expected VALID, got {res.status}"
    assert res.current_step == "pick_sample_vial"
    assert res.expected_step == "pipette_reagent"
    print(" -> [PASS] Step 1 validation")

    # Step 2: Skip directly to insert_centrifuge (Step 4)
    for _ in range(val.dwell_threshold):
        res = val.update("insert_centrifuge", 0.90)

    assert res.status == "SKIPPED", f"Expected SKIPPED, got {res.status}"
    assert "pipette_reagent" in res.skipped_steps
    assert "vortex_mix" in res.skipped_steps
    assert res.is_violation is True
    print(" -> [PASS] Skipped steps detection")

    # Step 3: Repetition of already completed step
    for _ in range(val.dwell_threshold):
        res = val.update("pick_sample_vial", 0.95)

    assert res.status == "REPETITION", f"Expected REPETITION, got {res.status}"
    print(" -> [PASS] Repetition detection")

    # Step 4: Reset
    val.reset()
    assert val.expected_step_idx == 0
    print(" -> [PASS] Reset function")
    print("[ALL PASS] SequenceValidator tests passed!\n")


def test_logger():
    print("Testing ExperimentLogger...")
    logger = ExperimentLogger(log_dir="logs/test_logs", experiment_name="Unit Test Session")

    ev1 = logger.log_event(
        event_type="STEP_CONFIRMED",
        step_id="pick_sample_vial",
        step_name="Pick Sample Vial",
        expected_step_id="pick_sample_vial",
        expected_step_name="Pick Sample Vial",
        confidence=0.95,
        status="VALID",
        message="Valid step",
    )
    assert ev1["status"] == "VALID"

    ev2 = logger.log_event(
        event_type="VIOLATION",
        step_id="insert_centrifuge",
        step_name="Insert Centrifuge",
        expected_step_id="pipette_reagent",
        expected_step_name="Pipette Reagent",
        confidence=0.88,
        status="SKIPPED",
        message="Skipped pipette reagent",
    )
    assert ev2["status"] == "SKIPPED"

    summary = logger.get_summary()
    assert summary["valid_steps_completed"] == 1
    assert summary["sequence_violations"] == 1
    assert summary["compliance_rate_percent"] == 50.0

    filepath = logger.close()
    assert os.path.exists(filepath)

    loaded = ExperimentLogger.load_log(filepath)
    assert loaded is not None
    assert len(loaded["events"]) == 3  # 2 events + 1 session end
    print(" -> [PASS] Structured JSON output and metrics verified.")
    print("[ALL PASS] ExperimentLogger tests passed!\n")


def test_perception_and_classifier():
    print("Testing Perception & Classifier pipeline...")
    extractor = LandmarkExtractor()
    classifier = StepClassifier()

    # Synthetic frame test
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = extractor.process_frame(dummy_frame)

    assert len(res.feature_vector) == extractor.TOTAL_DIM
    print(f" -> [PASS] Extracted feature vector of dimension: {len(res.feature_vector)}")

    # Add to sliding window
    for _ in range(35):
        classifier.add_frame(res.feature_vector)

    pred, conf, proba = classifier.predict(res.summary)
    assert isinstance(pred, str)
    assert 0.0 <= conf <= 1.0
    assert len(proba) > 0
    print(f" -> [PASS] Classifier prediction: '{pred}' (confidence: {conf})")

    extractor.close()
    print("[ALL PASS] Perception & Classifier tests passed!\n")


def test_capture_and_synthetic_stream():
    print("Testing VideoStream capture...")
    stream = VideoStream(src="synthetic", target_width=640, target_height=480)
    ret, frame = stream.read_frame()

    assert ret is True
    assert frame.shape == (480, 640, 3)
    stream.release()
    print(" -> [PASS] Synthetic video stream captured successfully.")
    print("[ALL PASS] VideoStream tests passed!\n")


if __name__ == "__main__":
    print("=" * 60)
    print(" RUNNING SYSTEM UNIT & INTEGRATION TESTS")
    print("=" * 60)
    test_sequence_validator()
    test_logger()
    test_perception_and_classifier()
    test_capture_and_synthetic_stream()
    print("=" * 60)
    print(" ALL SYSTEM TESTS PASSED SUCCESSFULLY! ")
    print("=" * 60)
