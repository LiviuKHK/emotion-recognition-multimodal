import streamlit as st
from main import predict_emotion
import tempfile

st.title("Emotion Recognition System (Audio + Text)")

uploaded_file = st.file_uploader("Upload audio file (.wav)", type=["wav"])

if uploaded_file is not None:
    # save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    st.audio(uploaded_file)

    if st.button("Predict Emotion"):
        result = predict_emotion(file_path)

        st.write("### Results")
        st.write("Audio prediction:", result["audio"])
        st.write("Text prediction:", result["text"])
        st.write("Final emotion:", result["final"])