"""
Streamlit Telemetry & Mission Control Dashboard for ISRO BAS Experiments.
Features real-time camera HUD, sequence progression tracking, live alert logs,
and an interactive JSON session audit log analyzer.
"""

import os
import warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
warnings.filterwarnings("ignore")

import cv2
import json
import time
import glob
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime

from capture import VideoStream
from perception import LandmarkExtractor
from classifier import StepClassifier
from sequence_validator import SequenceValidator
from alerts import VoiceAlertSystem
from logger import ExperimentLogger


# ---------------------------------------------------------
# Page Configuration & Futuristic Space Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="ISRO BAS | Human Activity Recognition Monitor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Dark Aerospace Mission Control Theme */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: 'Segoe UI', Roboto, sans-serif;
    }
    
    .mission-header {
        background: linear-gradient(135deg, #0d1b2a 0%, #1b263b 100%);
        border: 1px solid #38bdf8;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 18px;
        box-shadow: 0 4px 20px rgba(56, 189, 248, 0.15);
    }

    .telemetry-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 14px;
        margin-bottom: 10px;
    }

    .telemetry-title {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }

    .telemetry-value-active {
        font-size: 1.25rem;
        font-weight: 700;
        color: #38bdf8;
    }

    .telemetry-value-valid {
        font-size: 1.25rem;
        font-weight: 700;
        color: #10b981;
    }

    .telemetry-value-violation {
        font-size: 1.25rem;
        font-weight: 700;
        color: #ef4444;
    }
    
    .step-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 14px;
        margin-bottom: 8px;
        background: rgba(30, 41, 59, 0.6);
        border-radius: 8px;
        border-left: 4px solid #475569;
    }

    .step-item-active {
        border-left: 4px solid #f59e0b;
        background: rgba(245, 158, 11, 0.12);
    }

    .step-item-completed {
        border-left: 4px solid #10b981;
        background: rgba(16, 185, 129, 0.12);
    }

    .step-item-skipped {
        border-left: 4px solid #ef4444;
        background: rgba(239, 68, 68, 0.12);
    }

    .badge-completed {
        background-color: #059669;
        color: white;
        padding: 3px 8px;
        border-radius: 5px;
        font-weight: 600;
        font-size: 0.75rem;
    }

    .badge-active {
        background-color: #d97706;
        color: white;
        padding: 3px 8px;
        border-radius: 5px;
        font-weight: 600;
        font-size: 0.75rem;
    }

    .badge-skipped {
        background-color: #dc2626;
        color: white;
        padding: 3px 8px;
        border-radius: 5px;
        font-weight: 600;
        font-size: 0.75rem;
    }

    .badge-pending {
        background-color: #334155;
        color: #94a3b8;
        padding: 3px 8px;
        border-radius: 5px;
        font-size: 0.75rem;
    }

    .alert-box {
        background: rgba(220, 38, 38, 0.15);
        border-left: 4px solid #ef4444;
        padding: 10px 12px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    
    .success-box {
        background: rgba(16, 185, 129, 0.15);
        border-left: 4px solid #10b981;
        padding: 10px 12px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 12px;">
            <span style="font-size: 2.2rem;">🚀</span>
            <div>
                <h3 style="margin: 0; color: #38bdf8;">ISRO BAS</h3>
                <small style="color: #94a3b8;">Bio-Astronautics Assistant</small>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.subheader("⚙️ System Configuration")
    video_source_type = st.radio(
        "Video Input Source:",
        ("Webcam (Default)", "Synthetic Simulation", "Upload Video File"),
        index=0,
    )

    uploaded_file = None
    cam_index = 0
    if video_source_type == "Webcam (Default)":
        cam_index = st.number_input("Camera Index", min_value=0, max_value=5, value=0)
    elif video_source_type == "Upload Video File":
        uploaded_file = st.file_uploader("Upload Experiment Clip (.mp4)", type=["mp4", "avi", "mov"])

    inference_mode = st.selectbox(
        "Inference Engine:",
        ("Adaptive Kinematics (Instant Real-Time)", "Hybrid (ML + Heuristic)", "Pure ML Random Forest"),
        index=0,
    )

    dwell_frames = st.slider("Debounce / Dwell Frames", min_value=3, max_value=15, value=6, help="Consecutive frames required to lock step transition")

    voice_enabled = st.toggle("Enable Voice Alerts (pyttsx3)", value=True)
    record_session_video = st.checkbox("Save Local MP4 Recording", value=False)

    st.markdown("---")
    st.info("Protocol: Biological Sample Handling Sequence (5 Steps)")


# ---------------------------------------------------------
# Header Banner
# ---------------------------------------------------------
st.markdown(
    """
    <div class="mission-header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <h2 style="margin: 0; color: #38bdf8;">🛰️ Human Activity Recognition & Sequence Validator</h2>
                <p style="margin: 4px 0 0 0; color: #94a3b8;">
                    ISRO Smart India Hackathon Prototype • Edge-Compute Protocol Guidance
                </p>
            </div>
            <div>
                <span style="background: #1e293b; border: 1px solid #38bdf8; color: #38bdf8; padding: 6px 14px; border-radius: 20px; font-weight: bold; font-size: 0.85rem;">
                    ● OFFLINE ASSISTANT ACTIVE
                </span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_logs, tab_training = st.tabs([
    "🔴 Live Experiment Monitor",
    "📊 Session Audit & Logs",
    "🧠 Dataset & Model Status"
])


def render_checklist_html(val_obj):
    items = val_obj.get_progress_checklist()
    html = '<div style="margin-top: 8px;">'
    for it in items:
        status = it["status"]
        if status == "COMPLETED":
            badge = '<span class="badge-completed">✓ DONE</span>'
            cls = "step-item step-item-completed"
        elif status == "ACTIVE":
            badge = '<span class="badge-active">● ACTIVE</span>'
            cls = "step-item step-item-active"
        elif status == "SKIPPED":
            badge = '<span class="badge-skipped">⚠ SKIPPED</span>'
            cls = "step-item step-item-skipped"
        else:
            badge = '<span class="badge-pending">○ PENDING</span>'
            cls = "step-item"

        html += f'<div class="{cls}"><span><strong>{it["order"]}.</strong> {it["name"]}</span>{badge}</div>'
    html += '</div>'
    return html


def render_telemetry_cards(val_res):
    curr_cls = "telemetry-value-valid" if val_res.status == "VALID" else ("telemetry-value-violation" if val_res.is_violation else "telemetry-value-active")
    html = f"""
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px;">
        <div class="telemetry-card">
            <div class="telemetry-title">Current Detected Step</div>
            <div class="{curr_cls}">{val_res.current_step_name}</div>
            <small style="color: #94a3b8;">Conf: {int(val_res.confidence * 100)}% | State: {val_res.status}</small>
        </div>
        <div class="telemetry-card">
            <div class="telemetry-title">Next Expected Step</div>
            <div class="telemetry-value-active">{val_res.expected_step_name}</div>
            <small style="color: #94a3b8;">Progression: {val_res.progress_percent:.0f}%</small>
        </div>
    </div>
    """
    return html


# ---------------------------------------------------------
# TAB 1: Live Experiment Monitor
# ---------------------------------------------------------
with tab_live:
    col_video, col_telemetry = st.columns([1.5, 1.0])

    with col_video:
        st.subheader("📹 Live Video Stream & HUD Overlay")
        frame_placeholder = st.empty()
        alert_placeholder = st.empty()

        col_b1, col_b2, col_b3 = st.columns(3)
        start_button = col_b1.button("▶️ Start Live Stream", width="stretch", type="primary")
        stop_button = col_b2.button("⏹️ Stop Stream", width="stretch")
        reset_button = col_b3.button("🔄 Reset Protocol", width="stretch")

    with col_telemetry:
        st.subheader("📡 Real-time Protocol Telemetry")
        telemetry_placeholder = st.empty()

        st.markdown("#### 🎯 Sequence Progression")
        progress_bar_placeholder = st.empty()
        checklist_placeholder = st.empty()

        st.markdown("#### 📢 Alert Dispatch Log")
        alerts_history_placeholder = st.empty()

    # Fast Sequence Simulation Controls (Great for interactive presentation testing)
    with st.expander("🧪 Fast Sequence Simulation / Demo Controls (Click to Test State Machine)"):
        st.caption("Click buttons to test how the sequence validator and offline voice alerts respond:")
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        sim_step1 = sc1.button("1️⃣ Pick Vial")
        sim_step2 = sc2.button("2️⃣ Pipette")
        sim_step3 = sc3.button("3️⃣ Vortex")
        sim_step4 = sc4.button("4️⃣ Centrifuge")
        sim_step5 = sc5.button("5️⃣ Secure Latch")

        sc_skip1, sc_skip2 = st.columns(2)
        test_skip = sc_skip1.button("⚠️ Test Skip (Jump to Centrifuge)", width="stretch")
        test_oood = sc_skip2.button("⚠️ Test Out-of-Order Execution", width="stretch")

    # Initialize Session Objects
    if "validator" not in st.session_state or reset_button:
        st.session_state.validator = SequenceValidator()
        st.session_state.validator.dwell_threshold = dwell_frames
        st.session_state.logger = ExperimentLogger(experiment_name="ISRO BAS Live Session")
        st.session_state.alerts = VoiceAlertSystem(enabled=voice_enabled)
        st.session_state.alerts_list = []

    st.session_state.validator.dwell_threshold = dwell_frames
    st.session_state.alerts.set_enabled(voice_enabled)

    # Handle Simulation Clicks
    simulated_trigger = None
    if sim_step1:
        simulated_trigger = ("pick_sample_vial", 0.95)
    elif sim_step2:
        simulated_trigger = ("pipette_reagent", 0.95)
    elif sim_step3:
        simulated_trigger = ("vortex_mix", 0.95)
    elif sim_step4:
        simulated_trigger = ("insert_centrifuge", 0.95)
    elif sim_step5:
        simulated_trigger = ("secure_latch", 0.95)
    elif test_skip:
        simulated_trigger = ("insert_centrifuge", 0.98)  # Jump ahead!
    elif test_oood:
        simulated_trigger = ("secure_latch", 0.95)

    if simulated_trigger:
        step_id, conf = simulated_trigger
        for _ in range(dwell_frames):
            val_res = st.session_state.validator.update(step_id, conf, frame_idx=100)

        if val_res.alert_prompt:
            st.session_state.alerts.speak(val_res.alert_prompt)
            st.session_state.alerts_list.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "status": val_res.status,
                "text": val_res.alert_prompt
            })
            st.session_state.logger.log_event(
                event_type="STEP_CONFIRMED" if not val_res.is_violation else "VIOLATION",
                step_id=val_res.current_step,
                step_name=val_res.current_step_name,
                expected_step_id=val_res.expected_step,
                expected_step_name=val_res.expected_step_name,
                confidence=conf,
                status=val_res.status,
                message=val_res.message,
            )

    # Initial Telemetry Render
    val_snapshot = st.session_state.validator
    exp_step = val_snapshot.get_expected_step()
    exp_name = exp_step["name"] if exp_step else "Sequence Completed"
    curr_name = val_snapshot.step_map.get(val_snapshot.current_confirmed_step, {}).get("name", "Resting / Idle")

    initial_val_res = type('obj', (object,), {
        'current_step_name': curr_name,
        'expected_step_name': exp_name,
        'confidence': 1.0,
        'status': 'IDLE' if val_snapshot.current_confirmed_step == 'idle' else 'ACTIVE',
        'is_violation': False,
        'progress_percent': (len(val_snapshot.completed_steps) / max(1, len(val_snapshot.ordered_protocol_steps))) * 100
    })()

    telemetry_placeholder.markdown(render_telemetry_cards(initial_val_res), unsafe_allow_html=True)
    progress_bar_placeholder.progress(initial_val_res.progress_percent / 100.0, text=f"Protocol Completion: {int(initial_val_res.progress_percent)}%")
    checklist_placeholder.markdown(render_checklist_html(val_snapshot), unsafe_allow_html=True)

    if st.session_state.alerts_list:
        recent_alert_html = ""
        for a in reversed(st.session_state.alerts_list[-4:]):
            box_cls = "alert-box" if a["status"] in ("SKIPPED", "OUT_OF_ORDER") else "success-box"
            recent_alert_html += f'<div class="{box_cls}"><small style="color: #94a3b8;">[{a["time"]}] {a["status"]}</small><br/><strong>{a["text"]}</strong></div>'
        alerts_history_placeholder.markdown(recent_alert_html, unsafe_allow_html=True)
    else:
        alerts_history_placeholder.caption("No alerts triggered in this session yet.")

    # Live Stream Execution Loop
    if start_button:
        src = "synthetic"
        if video_source_type == "Webcam (Default)":
            src = cam_index
        elif video_source_type == "Upload Video File" and uploaded_file is not None:
            temp_path = os.path.join("logs", "temp_uploaded.mp4")
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())
            src = temp_path

        stream = VideoStream(src=src, record_output=record_session_video)
        extractor = LandmarkExtractor()
        classifier = StepClassifier()

        force_heuristic = (inference_mode == "Adaptive Kinematics (Instant Real-Time)")

        st.info("Live stream active. Move hands to test recognition, or click 'Stop Stream'.")

        frame_counter = 0
        while not stop_button:
            ret, frame = stream.read_frame()
            if not ret or frame is None:
                break

            frame_counter += 1

            # 1. Perception & Keypoint Extraction
            res = extractor.process_frame(frame)

            # 2. Step Classification
            classifier.add_frame(res.feature_vector)
            pred_step, conf, proba = classifier.predict(res.summary, force_heuristic=force_heuristic)

            # 3. Sequence Validation
            val_res = st.session_state.validator.update(pred_step, conf, frame_idx=frame_counter)

            # 4. Voice Alerts & Event Logging
            if val_res.is_step_transition and val_res.alert_prompt:
                st.session_state.alerts.speak(val_res.alert_prompt)
                st.session_state.alerts_list.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "status": val_res.status,
                    "text": val_res.alert_prompt
                })
                st.session_state.logger.log_event(
                    event_type="STEP_CONFIRMED" if not val_res.is_violation else "VIOLATION",
                    step_id=val_res.current_step,
                    step_name=val_res.current_step_name,
                    expected_step_id=val_res.expected_step,
                    expected_step_name=val_res.expected_step_name,
                    confidence=conf,
                    status=val_res.status,
                    message=val_res.message,
                )

            # 5. Live UI Telemetry Updates (Every Frame)
            telemetry_placeholder.markdown(render_telemetry_cards(val_res), unsafe_allow_html=True)
            progress_bar_placeholder.progress(val_res.progress_percent / 100.0, text=f"Protocol Completion: {int(val_res.progress_percent)}%")
            checklist_placeholder.markdown(render_checklist_html(st.session_state.validator), unsafe_allow_html=True)

            if st.session_state.alerts_list:
                recent_alert_html = ""
                for a in reversed(st.session_state.alerts_list[-4:]):
                    box_cls = "alert-box" if a["status"] in ("SKIPPED", "OUT_OF_ORDER") else "success-box"
                    recent_alert_html += f'<div class="{box_cls}"><small style="color: #94a3b8;">[{a["time"]}] {a["status"]}</small><br/><strong>{a["text"]}</strong></div>'
                alerts_history_placeholder.markdown(recent_alert_html, unsafe_allow_html=True)

            # 6. Render HUD Video Frame
            display = extractor.draw_hud_overlay(frame.copy(), res)
            frame_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", width="stretch")

            if val_res.is_violation:
                alert_placeholder.error(f"🚨 {val_res.alert_prompt}")
            else:
                alert_placeholder.empty()

            time.sleep(0.03)  # ~30 fps cap

        stream.release()
        extractor.close()


# ---------------------------------------------------------
# TAB 2: Session Audit Logs Analyzer
# ---------------------------------------------------------
with tab_logs:
    st.subheader("📑 Experiment Session Audit Logs & Compliance Inspector")
    log_files = ExperimentLogger.list_logs()

    if not log_files:
        st.warning("No JSON session logs recorded yet. Run a session in the Live Monitor to generate audit trails.")
    else:
        selected_log_file = st.selectbox("Select Session Log File:", log_files)
        log_data = ExperimentLogger.load_log(selected_log_file)

        if log_data:
            meta = log_data.get("metadata", {})
            events = log_data.get("events", [])

            # Metrics
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Session ID", meta.get("session_id", "N/A"))
            m2.metric("Duration", f"{meta.get('duration_seconds', 0)} sec")
            m3.metric("Violations Count", meta.get("sequence_violations", 0))
            m4.metric("Compliance Rate", f"{meta.get('compliance_rate_percent', 100)}%")

            st.markdown("---")
            st.subheader("🕒 Chronological Event Timeline")

            if events:
                df_events = pd.DataFrame(events)
                cols_to_show = ["event_id", "elapsed_seconds", "step_name", "status", "confidence", "message"]
                valid_cols = [c for c in cols_to_show if c in df_events.columns]
                st.dataframe(df_events[valid_cols], width="stretch")

                col_dl1, col_dl2 = st.columns(2)
                json_str = json.dumps(log_data, indent=2)
                col_dl1.download_button(
                    label="📥 Download JSON Audit Log",
                    data=json_str,
                    file_name=os.path.basename(selected_log_file),
                    mime="application/json",
                )
                csv_str = df_events.to_csv(index=False)
                col_dl2.download_button(
                    label="📥 Download CSV Event Trail",
                    data=csv_str,
                    file_name=os.path.basename(selected_log_file).replace(".json", ".csv"),
                    mime="text/csv",
                )


# ---------------------------------------------------------
# TAB 3: Dataset & Training Management
# ---------------------------------------------------------
with tab_training:
    st.subheader("🧠 Model Training & Dataset Explorer")

    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    step_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]

    col_ds1, col_ds2 = st.columns([1, 1])

    with col_ds1:
        st.markdown("#### 📁 Recorded Video Clips by Step")
        if not step_dirs:
            st.info("No step folders found in `./data/`. Run `python record_data.py` to record labeled clips.")
        else:
            clip_stats = []
            for sd in step_dirs:
                clips = glob.glob(os.path.join(data_dir, sd, "*.mp4"))
                clip_stats.append({"Step Name": sd, "Clip Count": len(clips)})
            df_clips = pd.DataFrame(clip_stats)
            st.dataframe(df_clips, width="stretch")

    with col_ds2:
        st.markdown("#### ⚡ Train Lightweight Classifier")
        st.caption("Trains a Random Forest classifier directly on sliding-window MediaPipe landmark features.")

        if st.button("🚀 Train Model Now", type="primary", width="stretch"):
            with st.spinner("Extracting landmarks and training classifier..."):
                from train import train_model
                success = train_model(data_dir="data", model_output="models/step_classifier.pkl")
                if success:
                    st.success("🎉 Model trained and saved to `models/step_classifier.pkl` successfully!")
                else:
                    st.warning("Training halted: please ensure video clips exist in `./data/<step_name>/clip_*.mp4`.")
