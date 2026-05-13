import librosa
import numpy as np


def load_audio(file_path, sr=16000):
    """
    Load audio file and resample it to a fixed sample rate.

    This ensures consistency across all audio samples,
    which is required for feature extraction and ML models.
    """
    
    # Load audio signal and resample to target sampling rate (default 16kHz)
    audio, sample_rate = librosa.load(file_path, sr=sr)
    
    return audio, sample_rate


if __name__ == "__main__":
    audio_path = "data/raw/sample.wav"

    # Load and standardize audio input
    audio, sr = load_audio(audio_path)

    print("Audio shape:", audio.shape)
    print("Sample rate:", sr)