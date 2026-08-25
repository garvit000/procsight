"""
Rule-based Sequence Validator State Machine for On-board BAS Experiments.
Tracks active experiment progress against the expected protocol, filters transient
ML classification jitter with dwell-time debouncing, and flags sequence violations
(skipped steps, out-of-order execution, repetitions).
"""

import json
import os
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class ValidationResult:
    """Outcome of a sequence validation update."""
    status: str  # 'VALID', 'SKIPPED', 'OUT_OF_ORDER', 'REPETITION', 'IDLE', 'TRANSITIONAL', 'SEQUENCE_COMPLETED'
    is_step_transition: bool
    current_step: str
    current_step_name: str
    expected_step: str
    expected_step_name: str
    confidence: float
    message: str
    skipped_steps: List[str] = field(default_factory=list)
    alert_prompt: str = ""
    is_violation: bool = False
    progress_percent: float = 0.0


class SequenceValidator:
    """
    Deterministic rule-based state machine for experiment sequence verification.
    """

    def __init__(self, config_path: str = "sequence_config.json"):
        self.config_path = config_path
        self.config = self._load_config()

        # Extract sequence steps (filtering out idle/transitional from the strict progression)
        self.all_steps: List[Dict[str, Any]] = self.config.get("steps", [])
        self.step_map: Dict[str, Dict[str, Any]] = {s["id"]: s for s in self.all_steps}

        self.ordered_protocol_steps: List[Dict[str, Any]] = [
            s for s in self.all_steps if not s.get("is_transitional", False)
        ]

        self.dwell_threshold: int = self.config.get("dwell_frames_threshold", 8)
        self.confidence_threshold: float = self.config.get("confidence_threshold", 0.55)

        # State variables
        self.expected_step_idx: int = 0  # Index into self.ordered_protocol_steps
        self.last_predicted_step: str = "idle"
        self.predicted_dwell_count: int = 0
        self.current_confirmed_step: str = "idle"
        self.completed_steps: List[str] = []
        self.violation_history: List[Dict[str, Any]] = []

    def _load_config(self) -> Dict[str, Any]:
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[Validator Warning] Could not read {self.config_path}: {e}")

        # Default fallback config
        return {
            "experiment_name": "ISRO BAS Sample Handling",
            "dwell_frames_threshold": 8,
            "confidence_threshold": 0.55,
            "steps": [
                {"id": "idle", "name": "Idle", "expected_order": 0, "is_transitional": true},
                {"id": "pick_sample_vial", "name": "Pick Sample Vial", "expected_order": 1, "is_transitional": false},
                {"id": "pipette_reagent", "name": "Pipette Reagent", "expected_order": 2, "is_transitional": false},
                {"id": "vortex_mix", "name": "Vortex Mix", "expected_order": 3, "is_transitional": false},
                {"id": "insert_centrifuge", "name": "Insert in Centrifuge", "expected_order": 4, "is_transitional": false},
                {"id": "secure_latch", "name": "Secure Safety Latch", "expected_order": 5, "is_transitional": false},
            ],
            "violation_messages": {
                "step_skipped": "Warning: Step {skipped_step} was skipped.",
                "out_of_order": "Alert: Expected {expected_step} but detected {detected_step}."
            }
        }

    def reset(self) -> None:
        """Reset sequence tracker to start of experiment."""
        self.expected_step_idx = 0
        self.last_predicted_step = "idle"
        self.predicted_dwell_count = 0
        self.current_confirmed_step = "idle"
        self.completed_steps = []
        self.violation_history = []

    def get_expected_step(self) -> Optional[Dict[str, Any]]:
        """Return the next expected protocol step object."""
        if self.expected_step_idx < len(self.ordered_protocol_steps):
            return self.ordered_protocol_steps[self.expected_step_idx]
        return None

    def update(
        self, predicted_step_id: str, confidence: float, frame_idx: int = 0
    ) -> ValidationResult:
        """
        Ingest a predicted step from the classifier, apply dwell debouncing,
        and validate step against expected sequence state.
        """
        # Step 1: Dwell Filtering (Debounce classifier noise)
        if predicted_step_id == self.last_predicted_step:
            self.predicted_dwell_count += 1
        else:
            self.last_predicted_step = predicted_step_id
            self.predicted_dwell_count = 1

        is_dwell_met = self.predicted_dwell_count >= self.dwell_threshold
        is_step_transition = is_dwell_met and (predicted_step_id != self.current_confirmed_step)

        if is_dwell_met:
            self.current_confirmed_step = predicted_step_id

        expected_obj = self.get_expected_step()
        expected_id = expected_obj["id"] if expected_obj else "completed"
        expected_name = expected_obj["name"] if expected_obj else "Experiment Completed"

        current_obj = self.step_map.get(self.current_confirmed_step, {"name": self.current_confirmed_step})
        current_name = current_obj.get("name", self.current_confirmed_step)

        # Total protocol steps
        total_steps = len(self.ordered_protocol_steps)
        progress = round((len(self.completed_steps) / total_steps) * 100.0, 1) if total_steps > 0 else 100.0

        # Case A: Idle / Transitional state
        if self.current_confirmed_step == "idle" or current_obj.get("is_transitional", False):
            return ValidationResult(
                status="IDLE",
                is_step_transition=is_step_transition,
                current_step=self.current_confirmed_step,
                current_step_name=current_name,
                expected_step=expected_id,
                expected_step_name=expected_name,
                confidence=confidence,
                message="Operator in resting/transition state",
                alert_prompt="",
                is_violation=False,
                progress_percent=progress,
            )

        # Case B: All steps already completed
        if self.expected_step_idx >= len(self.ordered_protocol_steps):
            return ValidationResult(
                status="SEQUENCE_COMPLETED",
                is_step_transition=is_step_transition,
                current_step=self.current_confirmed_step,
                current_step_name=current_name,
                expected_step="completed",
                expected_step_name="All Steps Completed",
                confidence=confidence,
                message="Experiment protocol completed successfully.",
                alert_prompt="",
                is_violation=False,
                progress_percent=100.0,
            )

        # Check if the confirmed step matches expected
        if self.current_confirmed_step == expected_id:
            # VALID STEP
            if is_step_transition:
                self.completed_steps.append(self.current_confirmed_step)
                self.expected_step_idx += 1
                progress = round((len(self.completed_steps) / total_steps) * 100.0, 1)

                is_all_done = self.expected_step_idx >= len(self.ordered_protocol_steps)
                alert_msg = "Experiment sequence completed." if is_all_done else f"{current_name} verified."

                return ValidationResult(
                    status="SEQUENCE_COMPLETED" if is_all_done else "VALID",
                    is_step_transition=True,
                    current_step=self.current_confirmed_step,
                    current_step_name=current_name,
                    expected_step="completed" if is_all_done else self.ordered_protocol_steps[self.expected_step_idx]["id"],
                    expected_step_name="Completed" if is_all_done else self.ordered_protocol_steps[self.expected_step_idx]["name"],
                    confidence=confidence,
                    message=f"Valid execution: {current_name}",
                    alert_prompt=alert_msg,
                    is_violation=False,
                    progress_percent=progress,
                )

            return ValidationResult(
                status="VALID",
                is_step_transition=False,
                current_step=self.current_confirmed_step,
                current_step_name=current_name,
                expected_step=expected_id,
                expected_step_name=expected_name,
                confidence=confidence,
                message=f"Currently performing: {current_name}",
                alert_prompt="",
                is_violation=False,
                progress_percent=progress,
            )

        # Case C: Step is already completed (Repetition)
        if self.current_confirmed_step in self.completed_steps:
            return ValidationResult(
                status="REPETITION",
                is_step_transition=is_step_transition,
                current_step=self.current_confirmed_step,
                current_step_name=current_name,
                expected_step=expected_id,
                expected_step_name=expected_name,
                confidence=confidence,
                message=f"Notice: {current_name} was already performed.",
                alert_prompt=f"Notice: {current_name} already completed." if is_step_transition else "",
                is_violation=False,
                progress_percent=progress,
            )

        # Case D: Step is ahead in the protocol -> SKIPPED STEPS
        protocol_ids = [s["id"] for s in self.ordered_protocol_steps]
        if self.current_confirmed_step in protocol_ids:
            detected_protocol_idx = protocol_ids.index(self.current_confirmed_step)
            if detected_protocol_idx > self.expected_step_idx:
                # Skipped one or more steps!
                skipped = protocol_ids[self.expected_step_idx : detected_protocol_idx]
                skipped_names = [self.step_map[sid]["name"] for sid in skipped]
                skipped_str = ", ".join(skipped_names)

                violation_alert = (
                    f"Warning! {skipped_str} was skipped. "
                    f"Please perform {self.step_map[skipped[0]]['name']} before continuing."
                )

                if is_step_transition:
                    self.violation_history.append({
                        "frame": frame_idx,
                        "type": "SKIPPED",
                        "detected": self.current_confirmed_step,
                        "skipped": skipped,
                    })

                return ValidationResult(
                    status="SKIPPED",
                    is_step_transition=is_step_transition,
                    current_step=self.current_confirmed_step,
                    current_step_name=current_name,
                    expected_step=expected_id,
                    expected_step_name=expected_name,
                    confidence=confidence,
                    message=f"Sequence Violation: Skipped {skipped_str}",
                    skipped_steps=skipped,
                    alert_prompt=violation_alert if is_step_transition else "",
                    is_violation=True,
                    progress_percent=progress,
                )

        # Case E: Unrecognized or Out of order action
        msg = f"Alert: Out of order action detected. Expected {expected_name}."
        if is_step_transition:
            self.violation_history.append({
                "frame": frame_idx,
                "type": "OUT_OF_ORDER",
                "detected": self.current_confirmed_step,
                "expected": expected_id,
            })

        return ValidationResult(
            status="OUT_OF_ORDER",
            is_step_transition=is_step_transition,
            current_step=self.current_confirmed_step,
            current_step_name=current_name,
            expected_step=expected_id,
            expected_step_name=expected_name,
            confidence=confidence,
            message=msg,
            alert_prompt=msg if is_step_transition else "",
            is_violation=True,
            progress_percent=progress,
        )

    def get_progress_checklist(self) -> List[Dict[str, Any]]:
        """
        Generate checklist items with status for the dashboard.
        Status: 'COMPLETED', 'ACTIVE', 'PENDING', 'SKIPPED'
        """
        checklist = []
        for idx, step in enumerate(self.ordered_protocol_steps):
            sid = step["id"]
            if sid in self.completed_steps:
                status = "COMPLETED"
            elif idx == self.expected_step_idx:
                status = "ACTIVE" if self.current_confirmed_step == sid else "PENDING"
            elif idx < self.expected_step_idx and sid not in self.completed_steps:
                status = "SKIPPED"
            else:
                status = "PENDING"

            checklist.append({
                "id": sid,
                "name": step["name"],
                "description": step.get("description", ""),
                "status": status,
                "order": idx + 1,
            })
        return checklist
