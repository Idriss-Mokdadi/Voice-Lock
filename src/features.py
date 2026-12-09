import numpy as np
import librosa

from src.config import FMAX, FMIN, FRAME_LENGTH, HOP_LENGTH, N_FFT, N_MELS, N_MFCC, PREEMPHASIS, SR
from src.vad import apply_vad

DELTA_WIDTH = 9
MIN_FRAMES = 3


def preemphasis(y, coef=PREEMPHASIS):
    y = np.asarray(y, dtype=np.float32)
    if y.size < 2:
        return y.copy()
    return np.append(y[0], y[1:] - coef * y[:-1]).astype(np.float32)


def mfcc(y, sr=SR):
    return librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        win_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        window="hamming",
        center=False,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
    )


def add_deltas(coeffs):
    n_frames = coeffs.shape[1]
    width = min(DELTA_WIDTH, n_frames if n_frames % 2 else n_frames - 1)
    d1 = librosa.feature.delta(coeffs, width=width, order=1)
    d2 = librosa.feature.delta(coeffs, width=width, order=2)
    return np.vstack([coeffs, d1, d2])


def cmvn(features):
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    return (features - mean) / np.maximum(std, 1e-8)


def extract_features(y, use_vad=True):
    y = np.asarray(y, dtype=np.float32).ravel()
    if use_vad:
        y = apply_vad(y)
        if y.size == 0:
            raise ValueError("Aucune parole détectée dans l'audio.")
    if y.size < N_FFT + (MIN_FRAMES - 1) * HOP_LENGTH:
        raise ValueError("Audio trop court pour extraire des caractéristiques.")
    coeffs = mfcc(preemphasis(y))
    features = add_deltas(coeffs).T
    return cmvn(features).astype(np.float32)


def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def extract_features_from_file(path, use_vad=True):
    return extract_features(load_audio(path), use_vad=use_vad)
