from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
HOME_CORPUS_DIR = DATA_DIR / "maison"
LIBRISPEECH_DIR = DATA_DIR / "librispeech"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SR = 16000
FRAME_DURATION = 0.025
HOP_DURATION = 0.010
FRAME_LENGTH = int(SR * FRAME_DURATION)
HOP_LENGTH = int(SR * HOP_DURATION)
N_FFT = 512
N_MELS = 26
N_MFCC = 13
PREEMPHASIS = 0.97
FMIN = 20
FMAX = SR // 2

RECORD_DURATION = 4.0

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
