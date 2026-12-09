
import sounddevice as sd
import soundfile as sf
from pathlib import Path
import numpy as np

SR = 16000
DURATION = 5

BASE_DIR = Path(__file__).resolve().parent.parent
PHRASES_DIR = BASE_DIR / "data" / "maison"


def record_person(person):
    folder = PHRASES_DIR / person
    folder.mkdir(parents=True, exist_ok=True)

    print(f"\nEnregistrement pour : {person}")

    for i in range(1, 11):
        input(f"\nPhrase {i}/10 : Appuie sur Entrée pour enregistrer...")
        print("Enregistrement... parle maintenant !")

        audio = sd.rec(
            int(DURATION * SR),
            samplerate=SR,
            channels=1,
            dtype="float32"
        )
        sd.wait()

        filename = folder / f"{i:02d}.wav"
        sf.write(filename, audio, SR)

        print(f"Enregistré : {filename.name}")

    print("\nTerminé ! Tes 10 fichiers audio sont prêts.")


if __name__ == "__main__":
    person = input("Nom du locuteur : ").strip().lower()
    record_person(person)
