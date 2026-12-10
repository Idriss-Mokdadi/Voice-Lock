import json
from pathlib import Path

import numpy as np
import librosa

from src.config import MODELS_DIR, SR
from src.features import extract_features
from src.gmm_ubm import llr_score, load_model

DEFAULT_THRESHOLD = 0.0


def load_threshold(models_dir):
    path = Path(models_dir) / "threshold.json"
    if not path.is_file():
        return DEFAULT_THRESHOLD
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])


def load_system(models_dir=MODELS_DIR, store=None):
    models_dir = Path(models_dir)
    ubm_path = models_dir / "ubm.joblib"
    ubm = load_model(ubm_path) if ubm_path.is_file() else None
    if store is not None:
        speakers = store.load_speakers()
        roles = {p["name"]: p["role"] for p in store.people()}
    else:
        speakers = {path.stem: load_model(path) for path in sorted((models_dir / "speakers").glob("*.joblib"))}
        roles = {name: "user" for name in speakers}
    return {"ubm": ubm, "speakers": speakers, "roles": roles, "threshold": load_threshold(models_dir)}


def prepare_audio(y, sr):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def _features(y, system):
    if system["ubm"] is None or not system["speakers"]:
        raise ValueError("Modèle non chargé : il manque models/ubm.joblib ou models/speakers/.")
    X = extract_features(y)
    if len(X) == 0:
        raise ValueError("Aucune parole détectée dans l'audio.")
    return X


def _threshold(system, threshold):
    return system["threshold"] if threshold is None else float(threshold)


def verify(y, person, system, threshold=None):
    if person not in system["speakers"]:
        raise ValueError(f"Personne inconnue : {person}")
    X = _features(y, system)
    score = llr_score(system["speakers"][person], system["ubm"], X)
    return score >= _threshold(system, threshold), score


def identify(y, system, threshold=None):
    X = _features(y, system)
    scores = {name: llr_score(model, system["ubm"], X) for name, model in system["speakers"].items()}
    best = max(scores, key=scores.get)
    return (best if scores[best] >= _threshold(system, threshold) else None), scores
