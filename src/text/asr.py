import whisper

# load Whisper ASR model (speech-to-text)
model = whisper.load_model("base")


def audio_to_text(audio_path):
    # transcribe audio file to text
    result = model.transcribe(audio_path)
    return result["text"]


if __name__ == "__main__":
    text = audio_to_text("data/raw/sample.wav")
    print("Transcription:", text)