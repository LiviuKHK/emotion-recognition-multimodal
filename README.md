# Emotion Recognition Multimodal System (Audio + Text)

## Overview

This project implements a multimodal emotion recognition system that combines audio and text analysis. The system processes speech signals, extracts acoustic features (MFCC), transcribes speech into text using Automatic Speech Recognition (ASR - Whisper), and performs emotion classification using machine learning models.

The final prediction is obtained through a simple rule-based fusion strategy between audio and text outputs.

---

## Project Structure

data/
  raw/                 # RAVDESS dataset + test audio files (sample.wav)
  processed/           # processed datasets (X.npy, text_dataset.csv)

src/
  audio/
    preprocess.py      # audio loading and normalization
    features.py        # MFCC feature extraction
    dataset_builder.py # builds audio dataset
    train_audio_model.py

  text/
    asr.py                     # speech-to-text using Whisper
    dataset_text_builder.py    # builds text dataset from audio
    train_text_model.py

  models/
    fusion_model.py     # rule-based fusion strategy

experiments/
  audio_only/           # saved audio model + results
  text_only/            # saved text model + results

main.py                 # inference pipeline (multimodal prediction)

---

## Pipeline Description

### Audio Modality
- Audio files are loaded and normalized to 16kHz
- MFCC features are extracted from the signal
- A Support Vector Machine (SVM) classifier is trained on these features

### Text Modality
- Audio is transcribed into text using Whisper ASR
- Text is converted into TF-IDF features
- A Logistic Regression classifier is trained on text data

### Fusion Strategy
- Predictions from audio and text models are combined
- If both models agree, that emotion is returned
- Otherwise, text prediction is prioritized due to stronger semantic information

---

## Models Used

- Audio model: SVM (MFCC features)
- Text model: Logistic Regression (TF-IDF features)
- ASR: Whisper base model
- Fusion: rule-based majority voting

---

## Evaluation Metrics

The models are evaluated using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-score

---

## How to Run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Train audio model
python src/audio/train_audio_model.py

### 3. Build text dataset
python src/text/dataset_text_builder.py

### 4. Train text model
python src/text/train_text_model.py

### 5. Run full system
python main.py

---

## Example Output

Audio prediction: happy  
Text prediction: angry  
Final emotion: angry  

---

## Notes

- Dataset used: RAVDESS
- Whisper is used only for transcription, not training
- Fusion is rule-based for interpretability
- System is designed for research and educational purposes in multimodal machine learning