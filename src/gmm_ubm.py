import copy
from pathlib import Path

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture


def train_ubm(features_list, n_components=64, seed=0):
    X = np.vstack(features_list)
    ubm = GaussianMixture(
        n_components=n_components,
        covariance_type="diag",
        max_iter=200,
        reg_covar=1e-3,
        random_state=seed,
    )
    return ubm.fit(X)


def map_adapt(ubm, features, relevance=16.0):
    X = np.asarray(features, dtype=np.float64)
    gamma = ubm.predict_proba(X)
    nk = gamma.sum(axis=0) + 1e-10
    Ek = (gamma.T @ X) / nk[:, None]
    alpha = nk / (nk + relevance)
    speaker = copy.deepcopy(ubm)
    speaker.means_ = alpha[:, None] * Ek + (1.0 - alpha[:, None]) * ubm.means_
    return speaker


def llr_score(speaker_gmm, ubm, features):
    X = np.asarray(features, dtype=np.float64)
    return float(speaker_gmm.score(X) - ubm.score(X))


def save_model(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_model(path):
    return joblib.load(Path(path))
