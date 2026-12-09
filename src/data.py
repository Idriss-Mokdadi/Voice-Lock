from pathlib import Path

from src.config import HOME_CORPUS_DIR, LIBRISPEECH_DIR
from src.features import extract_features_from_file

ENROLL_IDS = range(1, 7)
TEST_IDS = range(7, 11)
PARTS = {"enroll": ENROLL_IDS, "test": TEST_IDS}


def home_speakers(root=HOME_CORPUS_DIR):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*.wav")))


def home_files(person, part, root=HOME_CORPUS_DIR):
    if part not in PARTS:
        raise ValueError(f"part doit être 'enroll' ou 'test', pas '{part}'.")
    folder = Path(root) / person.lower()
    return [folder / f"{i:02d}.wav" for i in PARTS[part] if (folder / f"{i:02d}.wav").is_file()]


def librispeech_speaker_dirs(root=LIBRISPEECH_DIR):
    dirs = [d for d in Path(root).glob("**/dev-clean/*") if d.is_dir()]
    return sorted(dirs, key=lambda d: int(d.name) if d.name.isdigit() else d.name)


def librispeech_files(n_speakers=20, per_speaker=20, root=LIBRISPEECH_DIR):
    speakers = librispeech_speaker_dirs(root)[:n_speakers]
    files = []
    for speaker in speakers:
        files.extend(sorted(speaker.rglob("*.flac"))[:per_speaker])
    return files


def features_of(paths, use_vad=True, verbose=True):
    features = []
    for path in paths:
        try:
            x = extract_features_from_file(path, use_vad=use_vad)
        except ValueError as error:
            if verbose:
                print(f"Ignoré : {Path(path).name} ({error})")
            continue
        if len(x):
            features.append(x)
    return features
