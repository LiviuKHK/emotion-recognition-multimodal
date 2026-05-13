import os
import librosa
import numpy as np

from features import extract_mfcc  # MFCC feature extractor (audio representation for ML)


# Mapping between RAVDESS filename emotion codes and human-readable labels
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


def load_ravdess_dataset(base_path):
    # Lists that store features (X) and labels (y)
    X = []
    y = []

    # Iterate over actor folders in RAVDESS dataset
    for actor_folder in os.listdir(base_path):
        actor_path = os.path.join(base_path, actor_folder)

        # Skip non-directory files
        if not os.path.isdir(actor_path):
            continue

        for file in os.listdir(actor_path):
            if file.endswith(".wav"):

                file_path = os.path.join(actor_path, file)

                # Load audio signal (resampled to 16kHz for consistency)
                audio, sr = librosa.load(file_path, sr=16000)

                # Extract MFCC features (fixed-size representation of audio)
                mfcc = extract_mfcc(audio, sr)

                # Extract emotion label from filename encoding (RAVDESS format)
                emotion_code = file.split("-")[2]
                label = emotion_map[emotion_code]

                X.append(mfcc)
                y.append(label)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    base_path = "data/raw/ravdess"

    # Build dataset from raw audio files
    X, y = load_ravdess_dataset(base_path)

    print("Dataset shape:", X.shape)
    print("Labels shape:", y.shape)

    # Save processed dataset for model training
    np.save("data/processed/X.npy", X)
    np.save("data/processed/y.npy", y)

    print("Saved dataset!")