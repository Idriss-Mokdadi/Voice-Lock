import argparse
import time

from src.config import MODELS_DIR
from src.data import features_of, home_files, home_speakers, librispeech_files
from src.gmm_ubm import save_model, train_ubm


def ubm_files(source, n_speakers, per_speaker):
    if source == "librispeech":
        return librispeech_files(n_speakers=n_speakers, per_speaker=per_speaker)
    files = []
    for person in home_speakers():
        files.extend(home_files(person, "enroll"))
    return files


def main():
    parser = argparse.ArgumentParser(description="Entraîne le modèle du monde (UBM) et l'enregistre dans models/ubm.joblib.")
    parser.add_argument("--source", choices=["librispeech", "maison"], default="librispeech")
    parser.add_argument("--speakers", type=int, default=20)
    parser.add_argument("--per-speaker", type=int, default=20)
    parser.add_argument("--components", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(MODELS_DIR / "ubm.joblib"))
    args = parser.parse_args()

    files = ubm_files(args.source, args.speakers, args.per_speaker)
    if not files:
        raise SystemExit(f"Aucun fichier trouvé pour la source '{args.source}'.")
    print(f"Source : {args.source} | fichiers : {len(files)}")

    start = time.time()
    features = features_of(files)
    n_frames = sum(len(x) for x in features)
    print(f"Caractéristiques : {len(features)} fichiers, {n_frames} trames ({time.time() - start:.1f} s)")
    if n_frames < args.components * 10:
        raise SystemExit("Trop peu de trames pour ce nombre de composantes.")

    start = time.time()
    ubm = train_ubm(features, n_components=args.components, seed=args.seed)
    state = "convergé" if ubm.converged_ else "non convergé"
    print(f"UBM {args.components} gaussiennes : {state} après {ubm.n_iter_} itérations ({time.time() - start:.1f} s)")

    save_model(ubm, args.out)
    print(f"Enregistré : {args.out}")


if __name__ == "__main__":
    main()
