import numpy as np
import librosa
import whisper

from src.audio.features import extract_mfcc
from src.models.fusion_model import majority_vote

import joblib


# Load trained audio emotion classifier (SVM trained on MFCC features)
audio_model = joblib.load("experiments/audio_only/audio_model.pkl")

# Load trained text emotion classifier + TF-IDF vectorizer
text_model = joblib.load("experiments/text_only/text_model.pkl")
vectorizer = joblib.load("experiments/text_only/vectorizer.pkl")

# Load Whisper ASR model for speech-to-text conversion
asr_model = whisper.load_model("base")


def predict_audio(file_path):
    # Load audio file and resample to 16kHz (standard for speech processing)
    audio, sr = librosa.load(file_path, sr=16000)

    # Extract MFCC features (compact representation of audio signal)
    mfcc = extract_mfcc(audio, sr).reshape(1, -1)

    # Predict emotion using trained audio classifier
    return audio_model.predict(mfcc)[0]


def predict_text(file_path):
    # Convert speech to text using Whisper ASR model
    result = asr_model.transcribe(file_path, language="en")
    text = result["text"]

    # Transform text into TF-IDF feature vector
    vec = vectorizer.transform([text])

    # Predict emotion based on textual content
    return text_model.predict(vec)[0]


def predict_emotion(file_path):
    # Get independent predictions from both modalities
    audio_pred = predict_audio(file_path)
    text_pred = predict_text(file_path)

    # Fuse predictions using rule-based majority voting
    final_pred = majority_vote(audio_pred, text_pred)

    return {
        "audio": audio_pred,
        "text": text_pred,
        "final": final_pred
    }


if __name__ == "__main__":
    file_path = "data/raw/sample.wav"

    # Run full multimodal emotion prediction pipeline
    result = predict_emotion(file_path)

    print("\n--- RESULTS ---")
    print("Audio prediction:", result["audio"])
    print("Text prediction:", result["text"])
    print("FINAL emotion:", result["final"])