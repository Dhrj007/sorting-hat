"""Streamlit interface for Sorting Hat AI."""

from __future__ import annotations

import time

import pandas as pd
import plotly.express as px
import streamlit as st

from camera import capture_webcam_frames, decode_uploaded_image
from face_analysis import analyze_frames
from personality import QUESTIONS, default_personality_scores, score_answers
from sorting_hat_ai.config import FEATURE_GROUPS, HOUSE_COLORS, HOUSES
from sorting_hat_ai.database import leaderboard, save_result
from sorting_hat_ai.features import build_feature_vector
from sorting_hat_ai.predictor import house_description, predict_house
from sorting_hat_ai.sound import ensure_sound_effect
from voice_analysis import analyze_voice, load_audio_file, record_audio


st.set_page_config(page_title="Sorting Hat AI", page_icon="SH", layout="wide")

CUSTOM_CSS = """
<style>
body, .stApp {
    background: radial-gradient(circle at top, #2b2118 0%, #110f0d 42%, #080706 100%);
    color: #f4e7c5;
}
.block-container { padding-top: 1.5rem; }
h1, h2, h3 { color: #f8d77d; font-family: Georgia, serif; }
.hat-banner {
    border: 1px solid rgba(248, 215, 125, 0.45);
    background: rgba(32, 24, 18, 0.78);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
}
.result-box {
    border-left: 6px solid #f8d77d;
    background: rgba(255, 255, 255, 0.08);
    padding: 1rem;
    border-radius: 6px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _questionnaire() -> dict[str, float]:
    """Render questions and return normalized personality scores."""

    selected: list[str] = []
    for index, question in enumerate(QUESTIONS, start=1):
        labels = [f"{option.label}. {option.text}" for option in question.options]
        answer = st.radio(f"Q{index}. {question.prompt}", labels, key=f"question_{index}")
        selected.append(answer.split(".", 1)[0])
    return score_answers(selected) if selected else default_personality_scores()


def _vision_section() -> dict[str, float]:
    """Collect webcam or uploaded image input and return face features."""

    st.subheader("1. Face and Expression Analysis")
    mode = st.radio("Vision input", ["Upload image", "Local webcam"], horizontal=True)
    frames = []
    if mode == "Upload image":
        uploaded_image = st.file_uploader("Upload a clear face image", type=["jpg", "jpeg", "png"])
        image = decode_uploaded_image(uploaded_image)
        if image is not None:
            frames = [image]
    else:
        st.caption("Local webcam capture works when Streamlit runs on your own machine.")
        if st.button("Capture 3 seconds from webcam"):
            capture = capture_webcam_frames(seconds=3)
            if capture.error:
                st.warning(capture.error)
            frames = capture.frames

    result = analyze_frames(frames)
    if result.annotated_frame is not None:
        st.image(result.annotated_frame, caption="Face Mesh analysis frame", use_column_width=True)
    for warning in result.warnings:
        st.warning(warning)
    return result.features


def _voice_section() -> dict[str, float]:
    """Collect microphone or uploaded audio input and return voice features."""

    st.subheader("3. Voice Analysis")
    mode = st.radio("Voice input", ["Upload audio", "Local microphone"], horizontal=True)
    audio = None
    sample_rate = 16000

    if mode == "Upload audio":
        uploaded_audio = st.file_uploader("Upload a 10 second voice clip", type=["wav", "mp3", "m4a", "ogg"])
        if uploaded_audio is not None:
            try:
                audio, sample_rate = load_audio_file(uploaded_audio)
            except Exception as exc:
                st.error(f"Could not load audio: {exc}")
    else:
        st.caption("Microphone recording requires local execution and OS microphone permission.")
        if st.button("Record 10 seconds"):
            with st.spinner("Listening to your magical declaration..."):
                audio, sample_rate, error = record_audio(seconds=10)
            if error:
                st.warning(error)

    result = analyze_voice(audio, sample_rate)
    if result.transcript:
        st.info(f"Transcript: {result.transcript}")
    for warning in result.warnings:
        st.warning(warning)
    return result.features


def _show_magical_animation() -> None:
    """Display a short animated sorting sequence."""

    lines = [
        "Analyzing your magical signature...",
        "Detecting courage...",
        "Detecting intelligence...",
        "Detecting ambition...",
        "Listening for loyalty...",
        "Consulting the ancient brim...",
    ]
    placeholder = st.empty()
    for line in lines:
        placeholder.markdown(f"### {line}")
        time.sleep(0.45)
    placeholder.empty()


def _probability_chart(probabilities: dict[str, float]) -> None:
    """Render house probabilities as a bar chart."""

    df = pd.DataFrame({"house": list(probabilities), "probability": list(probabilities.values())})
    fig = px.bar(
        df,
        x="house",
        y="probability",
        color="house",
        color_discrete_map=HOUSE_COLORS,
        range_y=[0, 1],
    )
    fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


def _attribution_chart(attribution: dict[str, float]) -> None:
    """Render Grad-CAM-style grouped attribution from the neural model."""

    df = pd.DataFrame({"signal": list(attribution), "importance": list(attribution.values())})
    fig = px.bar(df, x="importance", y="signal", orientation="h", range_x=[0, 1])
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    """Run the Streamlit Sorting Hat ceremony."""

    st.markdown(
        "<div class='hat-banner'><h1>Sorting Hat AI</h1>"
        "<p>A multimodal Computer Vision + Voice + Personality sorting ceremony.</p></div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([2, 1])
    with right:
        st.subheader("Leaderboard")
        st.dataframe(leaderboard(), use_container_width=True, hide_index=True)

    with left:
        student_name = st.text_input("Student name", value="New Hogwarts Student")
        vision_features = _vision_section()

        st.subheader("2. Personality Questions")
        personality_scores = _questionnaire()
        st.write({key.title(): round(value, 2) for key, value in personality_scores.items()})

        voice_features = _voice_section()

        if st.button("Let the Sorting Hat decide", type="primary"):
            vector = build_feature_vector(personality_scores, vision_features, voice_features)
            with st.spinner("The Hat is thinking..."):
                _show_magical_animation()
                prediction = predict_house(vector, prefer_neural=True)
                save_result(student_name, prediction.house, prediction.confidence, personality_scores)

            st.audio(str(ensure_sound_effect()), format="audio/wav")
            house_color = HOUSE_COLORS.get(prediction.house, "#f8d77d")
            st.markdown(
                f"<div class='result-box' style='border-left-color:{house_color}'>"
                f"<h2>You belong to {prediction.house.upper()}!</h2>"
                f"<p>{house_description(prediction.house)}</p>"
                f"<p>Confidence: {prediction.confidence:.1%} using {prediction.model_name}</p>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.subheader("House Probabilities")
            _probability_chart(prediction.probabilities)
            st.subheader("Grad-CAM Style Signal Attribution")
            st.caption("This explains which feature groups most supported the neural model's chosen house.")
            _attribution_chart(prediction.attribution)

            with st.expander("Feature groups used"):
                for group, names in FEATURE_GROUPS.items():
                    st.write(f"{group}: {len(names)} features")


if __name__ == "__main__":
    main()
