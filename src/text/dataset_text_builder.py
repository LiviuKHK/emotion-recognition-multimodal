import os
import pandas as pd
import whisper

# load Whisper ASR model (used to convert speech → text)
model = whisper.load_model("base")

RAVDESS_PATH = "data/raw/ravdess"

data = []


def get_emotion_from_filename(filename):
    # RAVDESS encoding: emotion is stored in filename
    mapping = {
        "01": "neutral",
        "02": "calm",
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fearful",
        "07": "disgust",
        "08": "surprised"
    }
    emotion_code = filename.split("-")[2]
    return mapping.get(emotion_code, "unknown")


for root, _, files in os.walk(RAVDESS_PATH):
    for file in files:
        if file.endswith(".wav"):

            path = os.path.join(root, file)

            # speech-to-text using Whisper ASR
            result = model.transcribe(path, language="en")
            text = result["text"]

            # extract emotion label from filename
            emotion = get_emotion_from_filename(file)

            data.append([path, text, emotion])


# save dataset for text-based emotion model training
df = pd.DataFrame(data, columns=["path", "text", "emotion"])
df.to_csv("data/processed/text_dataset.csv", index=False)

print("Done! Saved text dataset.")