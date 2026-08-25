"""
Voice Alert System for On-board BAS Experiments.
Uses offline pyttsx3 Text-to-Speech in an asynchronous background worker
to deliver non-blocking spoken alerts with intelligent debouncing and throttling.
"""

import time
import threading
import queue
from typing import Optional, Dict

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False


class VoiceAlertSystem:
    """
    Non-blocking, thread-safe offline voice alert manager.
    """

    def __init__(
        self,
        rate: int = 175,
        volume: float = 1.0,
        cooldown_seconds: float = 3.5,
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.rate = rate
        self.volume = volume
        self.cooldown_seconds = cooldown_seconds

        self.last_spoken_time: Dict[str, float] = {}
        self.speech_queue: queue.Queue = queue.Queue(maxsize=10)
        self.alert_history = []
        self._lock = threading.Lock()
        self._running = True

        # Start worker thread
        self.worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.worker_thread.start()

    def _speech_worker(self) -> None:
        """
        Background worker that processes voice queue sequentially.
        Initializes TTS engine inside this thread for clean Windows COM compatibility.
        """
        engine = None
        if PYTTSX3_AVAILABLE:
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
                engine.setProperty("volume", self.volume)
            except Exception as e:
                print(f"[Alerts Warning] Could not initialize pyttsx3 engine: {e}")
                engine = None

        while self._running:
            try:
                text = self.speech_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if not self.enabled:
                self.speech_queue.task_done()
                continue

            print(f"[VOICE ALERT] >> \"{text}\"")

            if engine is not None:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[Alerts Warning] Error during TTS playback: {e}")
                    # Attempt engine re-init if driver encountered glitch
                    try:
                        engine = pyttsx3.init()
                        engine.setProperty("rate", self.rate)
                        engine.setProperty("volume", self.volume)
                    except Exception:
                        pass

            self.speech_queue.task_done()

    def speak(self, text: str, force: bool = False) -> bool:
        """
        Enqueue a spoken alert if cooldown period has passed for this message.
        """
        if not text or not self.enabled:
            return False

        clean_text = text.strip()
        now = time.time()

        with self._lock:
            last_time = self.last_spoken_time.get(clean_text, 0)
            if not force and (now - last_time < self.cooldown_seconds):
                # Throttled
                return False

            self.last_spoken_time[clean_text] = now
            self.alert_history.append({
                "timestamp": time.strftime("%H:%M:%S"),
                "text": clean_text,
            })

            # Keep alert history manageable
            if len(self.alert_history) > 50:
                self.alert_history.pop(0)

            # Put in queue if not full
            try:
                self.speech_queue.put_nowait(clean_text)
                return True
            except queue.Full:
                return False

    def trigger_violation_alert(self, violation_type: str, details: dict) -> bool:
        """
        Helper method to format and speak common violation alerts.
        """
        if violation_type == "SKIPPED":
            msg = f"Attention: Step {details.get('skipped_step', 'unknown')} was skipped."
        elif violation_type == "OUT_OF_ORDER":
            msg = f"Warning: Out of order action. Expected step is {details.get('expected_step', 'unknown')}."
        elif violation_type == "REPETITION":
            msg = f"Step {details.get('detected_step', 'current')} already completed."
        else:
            msg = details.get("message", "Sequence violation detected.")

        return self.speak(msg)

    def trigger_step_success(self, step_name: str) -> bool:
        """
        Optional verbal confirmation of valid step completion.
        """
        return self.speak(f"{step_name} completed.")

    def set_enabled(self, enabled: bool) -> None:
        """
        Mute or unmute voice alerts.
        """
        self.enabled = enabled

    def get_recent_alerts(self, limit: int = 10):
        """
        Retrieve recent alert entries for UI display.
        """
        with self._lock:
            return list(self.alert_history[-limit:])

    def shutdown(self) -> None:
        """
        Stop worker thread cleanly.
        """
        self._running = False
