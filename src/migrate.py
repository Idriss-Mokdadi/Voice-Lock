import argparse
import tomllib

from src.config import MODELS_DIR, ROOT
from src.gmm_ubm import load_model
from src.store import FirebaseStore

SECRETS_PATH = ROOT / ".streamlit" / "secrets.toml"


def main():
    parser = argparse.ArgumentParser(description="Copie les modèles locaux (models/speakers) vers Firebase Firestore.")
    parser.add_argument("--admin", nargs="*", default=[], help="Noms à créer avec le rôle administrateur.")
    args = parser.parse_args()

    if not SECRETS_PATH.is_file():
        raise SystemExit(f"Fichier introuvable : {SECRETS_PATH}")
    secrets = tomllib.loads(SECRETS_PATH.read_text(encoding="utf-8"))
    if "firebase" not in secrets:
        raise SystemExit("Section [firebase] absente de .streamlit/secrets.toml.")

    store = FirebaseStore(secrets["firebase"])
    admins = {name.lower() for name in args.admin}
    paths = sorted((MODELS_DIR / "speakers").glob("*.joblib"))
    if not paths:
        raise SystemExit("Aucun modèle dans models/speakers.")
    for path in paths:
        role = "admin" if path.stem in admins else "user"
        store.save_person(path.stem, load_model(path), role=role)
        print(f"Envoyé : {path.stem} ({role})")
    print(f"Comptes dans Firestore : {[p['name'] for p in store.people()]}")


if __name__ == "__main__":
    main()
