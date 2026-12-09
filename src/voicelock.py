import numpy as np
import librosa

from src.config import MODELS_DIR, SR


def load_system(models_dir=MODELS_DIR):
    return {"ubm": None, "speakers": {"amal": None, "idriss": None}, "threshold": 0.0}


def prepare_audio(y, sr):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def verify(y, person, system, threshold=None):
    t = system["threshold"] if threshold is None else threshold
    score = float(np.random.uniform(-1, 1))
    return score >= t, score


def identify(y, system, threshold=None):
    t = system["threshold"] if threshold is None else threshold
    scores = {name: float(np.random.uniform(-1, 1)) for name in system["speakers"]}
    best = max(scores, key=scores.get)
    return (best if scores[best] >= t else None), scores