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
# Page Configuration & Custom Futuristic Space Styling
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
    /* Dark Aerospace Theme */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: 'Segoe UI', Roboto, sans-serif;
    }
    
    .mission-header {
        background: linear-gradient(135deg, #0d1b2a 0%, #1b263b 100%);
        border: 1px solid #415a77;
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 229, 255, 0.1);
    }
    
    .metric-card {
        background: rgba(20, 27, 45, 0.7);
        border: 1px solid #2a3b5c;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        backdrop-filter: blur(8px);
    }
    
    .step-badge-valid {
        background-color: #059669;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    
    .step-badge-active {
        background-color: #d97706;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
        animation: pulse 1.5s infinite;
    }
    
    .step-badge-skipped {
        background-color: #dc2626;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    
    .step-badge-pending {
        background-color: #334155;
        color: #94a3b8;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
    }
    
    .alert-box {
        background: rgba(220, 38, 38, 0.15);
        border-left: 4px solid #ef4444;
        padding: 12px;
        border-radius: 6px;
        margin: 10px 0;
    }
    
    .success-box {
        background: rgba(16, 185, 129, 0.15);
        border-left: 4px solid #10b981;
        padding: 12px;
        border-radius: 6px;
        margin: 10px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar Controls & System Status
# ---------------------------------------------------------
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/b/bd/Indian_Space_Research_Organisation_Logo.svg/300px-Indian_Space_Research_Organisation_Logo.svg.png", width=90)
    st.title("ISRO BAS Mission Control")
    st.caption("Bio-Astronautics On-board Activity Assistant")
    st.markdown("---")

    st.subheader("⚙️ System Configuration")
    video_source_type = st.radio(
        "Video Input Source:",
        ("Webcam (Default)", "Synthetic Video Simulation", "Upload Video File"),
        index=0,
    )

    uploaded_file = None
    cam_index = 0
    if video_source_type == "Webcam (Default)":
        cam_index = st.number_input("Camera Index", min_value=0, max_value=5, value=0)
    elif video_source_type == "Upload Video File":
        uploaded_file = st.file_uploader("Upload Experiment Clip (.mp4)", type=["mp4", "avi", "mov"])

    voice_enabled = st.toggle("Enable Voice Alerts (pyttsx3)", value=True)
    record_session_video = st.checkbox("Save Local MP4 Recording", value=False)

    st.markdown("---")
    st.subheader("📋 Active Protocol")
    st.info("Biological Sample Handling Sequence (5 Steps)")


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
                    ISRO Smart India Hackathon Prototype • Offline Edge Inference System
                </p>
            </div>
            <div>
                <span style="background: #1e293b; border: 1px solid #38bdf8; color: #38bdf8; padding: 6px 14px; border-radius: 20px; font-weight: bold; font-size: 0.85rem;">
                    ● SYSTEM STANDALONE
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


# ---------------------------------------------------------
# TAB 1: Live Experiment Monitor
# ---------------------------------------------------------
with tab_live:
    col_video, col_telemetry = st.columns([1.6, 1.0])

    with col_video:
        st.subheader("📹 Live Video Stream & HUD Overlay")
        frame_placeholder = st.empty()
        alert_placeholder = st.empty()

        col_b1, col_b2, col_b3 = st.columns(3)
        start_button = col_b1.button("▶️ Start Live Stream", use_container_width=True, type="primary")
        stop_button = col_b2.button("⏹️ Stop Stream", use_container_width=True)
        reset_button = col_b3.button("🔄 Reset Protocol", use_container_width=True)

    with col_telemetry:
        st.subheader("📡 Real-time Protocol Telemetry")
        metric_col1, metric_col2 = st.columns(2)
        curr_step_metric = metric_col1.empty()
        next_step_metric = metric_col2.empty()

        st.markdown("#### 🎯 Sequence Progression")
        progress_bar_placeholder = st.empty()
        checklist_placeholder = st.empty()

        st.markdown("#### 📢 Alert Dispatch Log")
        alerts_history_placeholder = st.empty()

    # Manual Sequence Simulation Controls (Great for Demos & Testing without camera props)
    with st.expander("🧪 Fast Sequence Simulation / Demo Controls (Click to Test State Machine)"):
        st.caption("Test how the sequence validator and offline voice alerts respond to various step sequences:")
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        sim_step1 = sc1.button("1️⃣ Pick Vial")
        sim_step2 = sc2.button("2️⃣ Pipette")
        sim_step3 = sc3.button("3️⃣ Vortex")
        sim_step4 = sc4.button("4️⃣ Centrifuge")
        sim_step5 = sc5.button("5️⃣ Secure Latch")

        sc_skip1, sc_skip2 = st.columns(2)
        test_skip = sc_skip1.button("⚠️ Test Skip (Jump to Centrifuge)", use_container_width=True)
        test_oood = sc_skip2.button("⚠️ Test Out-of-Order Execution", use_container_width=True)

    # Manage Session State
    if "validator" not in st.session_state or reset_button:
        st.session_state.validator = SequenceValidator()
        st.session_state.logger = ExperimentLogger(experiment_name="ISRO BAS Live Session")
        st.session_state.alerts = VoiceAlertSystem(enabled=voice_enabled)
        st.session_state.alerts_list = []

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
        val_res = st.session_state.validator.update(step_id, conf, frame_idx=100)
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

    # Render Telemetry Widgets
    val_snapshot = st.session_state.validator
    exp_step = val_snapshot.get_expected_step()
    exp_name = exp_step["name"] if exp_step else "Sequence Completed"
    curr_name = val_snapshot.step_map.get(val_snapshot.current_confirmed_step, {}).get("name", "Resting / Idle")

    curr_step_metric.metric("Current Activity", curr_name)
    next_step_metric.metric("Next Expected Step", exp_name)

    # Progress bar
    total_p_steps = len(val_snapshot.ordered_protocol_steps)
    progress_val = (len(val_snapshot.completed_steps) / total_p_steps) if total_p_steps > 0 else 1.0
    progress_bar_placeholder.progress(progress_val, text=f"Protocol Completion: {int(progress_val * 100)}%")

    # Checklist
    checklist_items = val_snapshot.get_progress_checklist()
    checklist_html = '<div style="margin-top: 10px;">'
    for item in checklist_items:
        status = item["status"]
        if status == "COMPLETED":
            badge = '<span class="step-badge-valid">✓ COMPLETED</span>'
        elif status == "ACTIVE":
            badge = '<span class="step-badge-active">● ACTIVE</span>'
        elif status == "SKIPPED":
            badge = '<span class="step-badge-skipped">⚠ SKIPPED</span>'
        else:
            badge = '<span class="step-badge-pending">○ PENDING</span>'

        checklist_html += f"""
        <div style="display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; margin-bottom: 6px; background: rgba(30, 41, 59, 0.5); border-radius: 6px;">
            <span><strong>{item['order']}.</strong> {item['name']}</span>
            {badge}
        </div>
        """
    checklist_html += "</div>"
    checklist_placeholder.markdown(checklist_html, unsafe_allow_html=True)

    # Alert log in sidebar
    if st.session_state.alerts_list:
        recent_alert_html = ""
        for a in reversed(st.session_state.alerts_list[-4:]):
            box_cls = "alert-box" if a["status"] in ("SKIPPED", "OUT_OF_ORDER") else "success-box"
            recent_alert_html += f"""
            <div class="{box_cls}">
                <small style="color: #94a3b8;">[{a['time']}] {a['status']}</small><br/>
                <strong>{a['text']}</strong>
            </div>
            """
        alerts_history_placeholder.markdown(recent_alert_html, unsafe_allow_html=True)
    else:
        alerts_history_placeholder.caption("No alerts triggered in this session yet.")

    # Live Stream Execution Loop
    if start_button:
        src = "synthetic"
        if video_source_type == "Webcam (Default)":
            src = cam_index
        elif video_source_type == "Upload Video File" and uploaded_file is not None:
            # Save uploaded temp file
            temp_path = os.path.join("logs", "temp_uploaded.mp4")
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())
            src = temp_path

        stream = VideoStream(src=src, record_output=record_session_video)
        extractor = LandmarkExtractor()
        classifier = StepClassifier()

        st.info("Live stream active. Press 'Stop Stream' to halt.")

        frame_counter = 0
        while not stop_button:
            ret, frame = stream.read_frame()
            if not ret or frame is None:
                break

            frame_counter += 1

            # Process Perception & Classifier
            res = extractor.process_frame(frame)
            classifier.add_frame(res.feature_vector)
            pred_step, conf, proba = classifier.predict(res.summary)

            # Update Validator
            val_res = st.session_state.validator.update(pred_step, conf, frame_idx=frame_counter)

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

            # Render HUD
            display = extractor.draw_hud_overlay(frame.copy(), res)
            frame_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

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
                st.dataframe(df_events[valid_cols], use_container_width=True)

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
            st.dataframe(df_clips, use_container_width=True)

    with col_ds2:
        st.markdown("#### ⚡ Train Lightweight Classifier")
        st.caption("Trains a Random Forest classifier directly on sliding-window MediaPipe landmark features.")

        if st.button("🚀 Train Model Now", type="primary", use_container_width=True):
            with st.spinner("Extracting landmarks and training classifier..."):
                from train import train_model
                success = train_model(data_dir="data", model_output="models/step_classifier.pkl")
                if success:
                    st.success("🎉 Model trained and saved to `models/step_classifier.pkl` successfully!")
                else:
                    st.warning("Training halted: please ensure video clips exist in `./data/<step_name>/clip_*.mp4`.")
