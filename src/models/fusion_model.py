import numpy as np


def majority_vote(audio_pred, text_pred):
    
    # If both models agree, confidence is higher
    if audio_pred == text_pred:
        return audio_pred

    # Otherwise, prioritize text-based prediction
    # (text is usually more robust due to semantic information from ASR)
    return text_pred