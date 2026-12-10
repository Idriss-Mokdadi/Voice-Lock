import argparse
import getpass
import hashlib
import hmac
import json
import re
import secrets
from pathlib import Path

import numpy as np

from src.config import ROOT
from src.features import extract_features
from src.gmm_ubm import map_adapt

PBKDF2_ITERATIONS = 200_000
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{1,29}$")
MIN_ENROLL_SECONDS = 8.0
FRAMES_PER_SECOND = 100


def hash_password(password, iterations=PBKDF2_ITERATIONS):
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def check_password(password, stored):
    try:
        algorithm, iterations, salt_hex, digest_hex = stored.split("$")
    except (AttributeError, ValueError):
        return False
    if algorithm != "pbkdf2_sha256":
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations))
    return hmac.compare_digest(digest.hex(), digest_hex)


def check_admin_credentials(username, password, admin_config):
    if not admin_config or not username or not password:
        return False
    same_user = hmac.compare_digest(username.strip().lower(), str(admin_config.get("username", "")).strip().lower())
    good_password = check_password(password, admin_config.get("password_hash", ""))
    return same_user and good_password


def normalize_name(name):
    name = (name or "").strip().lower().replace(" ", "_")
    if not NAME_PATTERN.match(name):
        raise ValueError("Nom invalide : 2 à 30 caractères, lettres minuscules, chiffres, _ ou -, en commençant par une lettre.")
    return name


def enroll_from_audio(audios, ubm, relevance=16.0, min_seconds=MIN_ENROLL_SECONDS):
    features, skipped = [], 0
    for y in audios:
        try:
            features.append(extract_features(y))
        except ValueError:
            skipped += 1
    n_frames = sum(len(x) for x in features)
    seconds = n_frames / FRAMES_PER_SECOND
    if seconds < min_seconds:
        raise ValueError(f"Pas assez de parole : {seconds:.1f} s détectées, il en faut au moins {min_seconds:.0f} s.")
    model = map_adapt(ubm, np.vstack(features), relevance=relevance)
    return model, round(seconds, 1), skipped


def ask_password():
    password = getpass.getpass("Mot de passe administrateur : ")
    if len(password) < 8:
        raise SystemExit("Mot de passe trop court (8 caractères minimum).")
    if password != getpass.getpass("Confirmer : "):
        raise SystemExit("Les deux mots de passe sont différents.")
    return password


def toml_section(name, values):
    lines = [f"[{name}]"] + [f"{key} = {json.dumps(str(value))}" for key, value in values.items()]
    return "\n".join(lines) + "\n"


def build_secrets(key_path, username, password_hash):
    firebase = json.loads(Path(key_path).read_text(encoding="utf-8"))
    if firebase.get("type") != "service_account":
        raise SystemExit("Ce fichier n'est pas une clé de compte de service Firebase.")
    return toml_section("admin", {"username": username, "password_hash": password_hash}) + "\n" + toml_section("firebase", firebase)


def main():
    parser = argparse.ArgumentParser(description="Outils de comptes Voice Lock.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hash")
    make = sub.add_parser("secrets")
    make.add_argument("key_json")
    make.add_argument("--username", default="admin")
    args = parser.parse_args()
    if args.command == "hash":
        print(hash_password(ask_password()))
        return
    out = ROOT / ".streamlit" / "secrets.toml"
    text = build_secrets(args.key_json, args.username.strip().lower(), hash_password(ask_password()))
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Écrit : {out}")
    print("Copiez ce contenu dans Streamlit Cloud > Settings > Secrets.")


if __name__ == "__main__":
    main()
