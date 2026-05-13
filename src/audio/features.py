import librosa
import numpy as np


def extract_mfcc(audio, sr, n_mfcc=13):
    """
    Extract MFCC (Mel-Frequency Cepstral Coefficients)
    - standard audio feature used for speech/emotion recognition
    """
    
    # Compute MFCC features from audio signal
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)

    # Convert variable-length time series into fixed-size vector
    # by taking mean over time axis (required for classical ML models)
    mfcc_mean = np.mean(mfcc, axis=1)

    return mfcc_mean


if __name__ == "__main__":
    audio_path = "data/raw/sample.wav"

    # Load audio file at fixed sampling rate (16kHz standard for speech)
    audio, sr = librosa.load(audio_path, sr=16000)

    # Extract MFCC feature vector
    mfcc = extract_mfcc(audio, sr)

    print("MFCC shape:", mfcc.shape)
    print(mfcc)