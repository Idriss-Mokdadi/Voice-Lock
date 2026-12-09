import argparse

import numpy as np

from src.config import MODELS_DIR
from src.data import features_of, home_files, home_speakers
from src.gmm_ubm import load_model, map_adapt, save_model


def enroll(person, ubm, relevance=16.0, models_dir=MODELS_DIR):
    features = features_of(home_files(person, "enroll"))
    if not features:
        raise SystemExit(f"Aucun fichier d'enrôlement utilisable pour '{person}'.")
    X = np.vstack(features)
    model = map_adapt(ubm, X, relevance=relevance)
    path = models_dir / "speakers" / f"{person.lower()}.joblib"
    save_model(model, path)
    print(f"{person} : {len(features)} fichiers, {len(X)} trames ({len(X) / 100:.1f} s de parole) -> {path}")


def main():
    parser = argparse.ArgumentParser(description="Crée le modèle de chaque personne par adaptation MAP de l'UBM.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--person")
    parser.add_argument("--relevance", type=float, default=16.0)
    args = parser.parse_args()

    ubm_path = MODELS_DIR / "ubm.joblib"
    if not ubm_path.is_file():
        raise SystemExit("models/ubm.joblib introuvable : lancez d'abord python -m src.train_ubm.")
    ubm = load_model(ubm_path)

    people = home_speakers() if args.all else [args.person.lower()]
    if not people:
        raise SystemExit("Aucune personne trouvée dans data/maison.")
    for person in people:
        enroll(person, ubm, relevance=args.relevance)


if __name__ == "__main__":
    main()
