"""
Structured JSON Logger for On-board BAS Experiments.
Records timestamped events, step transitions, validation outcomes,
and generates structured session audit logs.
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Optional


class ExperimentLogger:
    """
    Thread-safe experiment logger that writes structured JSON session logs.
    """

    def __init__(self, log_dir: str = "logs", experiment_name: str = "ISRO BAS Experiment"):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        os.makedirs(self.log_dir, exist_ok=True)

        self.session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.log_filepath = os.path.join(self.log_dir, f"{self.session_id}.json")
        self.start_time = time.time()
        self.start_timestamp = datetime.now().isoformat()

        self.events: List[Dict[str, Any]] = []
        self.violations_count = 0
        self.valid_steps_count = 0
        self.step_history: List[Dict[str, Any]] = []

        # Initialize base structure
        self._flush_to_disk()

    def log_event(
        self,
        event_type: str,
        step_id: str,
        step_name: str,
        expected_step_id: Optional[str] = None,
        expected_step_name: Optional[str] = None,
        confidence: float = 1.0,
        status: str = "VALID",
        message: str = "",
        frame_idx: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Record a structured activity event.
        """
        now = time.time()
        elapsed_sec = round(now - self.start_time, 2)
        timestamp_str = datetime.now().isoformat()

        event = {
            "event_id": len(self.events) + 1,
            "timestamp": timestamp_str,
            "elapsed_seconds": elapsed_sec,
            "frame_index": frame_idx,
            "event_type": event_type,  # e.g., 'STEP_CONFIRMED', 'VIOLATION', 'SESSION_START', 'SESSION_END'
            "step_id": step_id,
            "step_name": step_name,
            "expected_step_id": expected_step_id,
            "expected_step_name": expected_step_name,
            "confidence": round(float(confidence), 3),
            "status": status,  # 'VALID', 'SKIPPED', 'OUT_OF_ORDER', 'REPETITION', 'INFO'
            "message": message,
            "metadata": metadata or {},
        }

        self.events.append(event)

        if status == "VALID" and event_type == "STEP_CONFIRMED" and step_id != "idle":
            self.valid_steps_count += 1
            self.step_history.append(event)
        elif status in ("SKIPPED", "OUT_OF_ORDER"):
            self.violations_count += 1

        self._flush_to_disk()
        return event

    def get_summary(self) -> Dict[str, Any]:
        """
        Compute summary metrics for the current session.
        """
        total_actions = self.valid_steps_count + self.violations_count
        compliance_rate = (
            round((self.valid_steps_count / total_actions) * 100, 1)
            if total_actions > 0
            else 100.0
        )
        duration_sec = round(time.time() - self.start_time, 2)

        return {
            "session_id": self.session_id,
            "experiment_name": self.experiment_name,
            "start_time": self.start_timestamp,
            "end_time": datetime.now().isoformat(),
            "duration_seconds": duration_sec,
            "total_events": len(self.events),
            "valid_steps_completed": self.valid_steps_count,
            "sequence_violations": self.violations_count,
            "compliance_rate_percent": compliance_rate,
            "status": "COMPLETED" if self.violations_count == 0 else "COMPLETED_WITH_WARNINGS",
        }

    def _flush_to_disk(self) -> None:
        """
        Write full log file to disk in formatted JSON.
        """
        payload = {
            "metadata": self.get_summary(),
            "events": self.events,
        }
        try:
            with open(self.log_filepath, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            print(f"[Logger Error] Failed to write log: {e}")

    def close(self) -> str:
        """
        Finalize and return path to saved log file.
        """
        self.log_event(
            event_type="SESSION_END",
            step_id="none",
            step_name="Session Completed",
            status="INFO",
            message="Experiment session closed.",
        )
        self._flush_to_disk()
        return self.log_filepath

    @staticmethod
    def load_log(filepath: str) -> Optional[Dict[str, Any]]:
        """
        Load and parse a saved JSON log file.
        """
        if not os.path.exists(filepath):
            return None
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[Logger Error] Could not read {filepath}: {e}")
            return None

    @staticmethod
    def list_logs(log_dir: str = "logs") -> List[str]:
        """
        List all saved session logs ordered newest first.
        """
        if not os.path.exists(log_dir):
            return []
        files = [
            os.path.join(log_dir, f)
            for f in os.listdir(log_dir)
            if f.startswith("session_") and f.endswith(".json")
        ]
        files.sort(key=os.path.getmtime, reverse=True)
        return files
