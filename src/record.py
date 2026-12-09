import argparse

import numpy as np
import sounddevice as sd
import soundfile as sf

from src.config import HOME_CORPUS_DIR, RECORD_DURATION, SR

PHRASES = [
    "Bonjour, je souhaite ouvrir la porte du laboratoire.",
    "Le traitement du signal audio commence par l'échantillonnage.",
    "Ma voix est ma clé, elle ne ressemble à aucune autre.",
    "Aujourd'hui il fait beau et le ciel est très clair.",
    "Les coefficients cepstraux décrivent le timbre de la voix.",
    "Je confirme mon identité en lisant cette phrase à voix haute.",
    "Un, deux, trois, quatre, cinq, six, sept, huit, neuf, dix.",
    "La transformée de Fourier rapide calcule le spectre.",
    "Merci de vérifier mon identité avant de m'ouvrir.",
    "Le projet Voice Lock reconnaît la personne qui parle.",
]


def record(duration=RECORD_DURATION, sr=SR):
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


def check_level(y):
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak >= 0.99:
        return "trop fort (saturation), éloignez-vous du micro"
    if peak < 0.05:
        return "trop faible, rapprochez-vous du micro"
    return None


def main():
    parser = argparse.ArgumentParser(description="Enregistre les phrases d'une personne pour le corpus maison.")
    parser.add_argument("--person", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--duration", type=float, default=RECORD_DURATION)
    args = parser.parse_args()

    out_dir = HOME_CORPUS_DIR / args.person.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Micro : {sd.query_devices(kind='input')['name']}")
    print(f"Dossier : {out_dir}")

    index = args.start
    last = args.start + args.count - 1
    while index <= last:
        phrase = PHRASES[(index - 1) % len(PHRASES)]
        input(f"\n[{index}/{last}] Appuyez sur Entrée, puis lisez : « {phrase} »")
        print(f"Enregistrement pendant {args.duration:.0f} s...")
        y = record(args.duration)
        problem = check_level(y)
        if problem:
            print(f"Niveau {problem}. On recommence cette phrase.")
            continue
        path = out_dir / f"{index:02d}.wav"
        sf.write(path, y, SR, subtype="PCM_16")
        print(f"Enregistré : {path.name}")
        index += 1

    print("\nTerminé.")


if __name__ == "__main__":
    main()