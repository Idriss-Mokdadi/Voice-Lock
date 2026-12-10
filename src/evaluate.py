import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.config import FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from src.data import features_of, home_files, librispeech_speaker_dirs
from src.gmm_ubm import llr_score
from src.voicelock import load_system

UNKNOWN = "inconnu"


def score_row(features, system, names):
    return [llr_score(system["speakers"][n], system["ubm"], features) for n in names]


def score_matrix(system):
    names = sorted(system["speakers"])
    labels, scores = [], []
    for person in names:
        for X in features_of(home_files(person, "test")):
            labels.append(person)
            scores.append(score_row(X, system, names))
    return labels, names, np.array(scores)


def unknown_scores(system, names, n_speakers=10, per_speaker=2):
    if n_speakers <= 0:
        return np.zeros((0, len(names)))
    rows = []
    for speaker in librispeech_speaker_dirs()[-n_speakers:]:
        for X in features_of(sorted(speaker.rglob("*.flac"))[:per_speaker]):
            rows.append(score_row(X, system, names))
    return np.array(rows).reshape(-1, len(names))


def split_trials(labels, names, scores, unknown):
    genuine, impostor = [], []
    for label, row in zip(labels, scores):
        for name, s in zip(names, row):
            (genuine if name == label else impostor).append(s)
    impostor.extend(unknown.ravel())
    return np.array(genuine), np.array(impostor)


def far_frr(genuine, impostor, thresholds):
    far = np.array([(impostor >= t).mean() for t in thresholds])
    frr = np.array([(genuine < t).mean() for t in thresholds])
    return far, frr


def compute_eer(genuine, impostor):
    scores = np.sort(np.concatenate([genuine, impostor]))
    thresholds = np.concatenate([[scores[0] - 1e-6], (scores[:-1] + scores[1:]) / 2, [scores[-1] + 1e-6]])
    far, frr = far_frr(genuine, impostor, thresholds)
    gap = np.abs(far - frr)
    best = np.flatnonzero(np.isclose(gap, gap.min()))
    if best.size > 1 and np.isclose(far[best], 0).all() and np.isclose(frr[best], 0).all():
        threshold = (impostor.max() + genuine.min()) / 2
        return 0.0, float(threshold)
    i = best[best.size // 2]
    return float((far[i] + frr[i]) / 2), float(thresholds[i])


def plot_det(genuine, impostor, path):
    scores = np.sort(np.concatenate([genuine, impostor]))
    far, frr = far_frr(genuine, impostor, scores)
    clip = lambda p: norm.ppf(np.clip(p, 0.005, 0.995))
    ticks = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    eer, _ = compute_eer(genuine, impostor)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(clip(far), clip(frr), drawstyle="steps-post", lw=3, label=f"GMM-UBM (EER = {100 * eer:.1f} %)")
    ax.plot(clip(ticks), clip(ticks), "k--", lw=0.8, label="FAR = FRR")
    ax.plot(clip(eer), clip(eer), "o", color="tab:red", ms=8, label="Point EER")
    if eer == 0:
        ax.text(clip(0.03), clip(0.25), "Séparation parfaite :\nla courbe longe les axes", fontsize=9)
    ax.set_xticks(clip(ticks), [f"{100 * t:g}" for t in ticks])
    ax.set_yticks(clip(ticks), [f"{100 * t:g}" for t in ticks])
    ax.set_xlim(clip(0.005), clip(0.5))
    ax.set_ylim(clip(0.005), clip(0.5))
    ax.set_xlabel("Taux de fausses acceptations FAR (%)")
    ax.set_ylabel("Taux de faux rejets FRR (%)")
    ax.set_title("Courbe DET")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_scores(genuine, impostor, threshold, path):
    bins = np.linspace(min(genuine.min(), impostor.min()), max(genuine.max(), impostor.max()), 30)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(impostor, bins=bins, alpha=0.6, label=f"Imposteurs ({len(impostor)})", color="tab:red")
    ax.hist(genuine, bins=bins, alpha=0.6, label=f"Clients ({len(genuine)})", color="tab:green")
    ax.axvline(threshold, color="k", ls="--", label=f"Seuil = {threshold:.2f}")
    ax.set_xlabel("Score LLR")
    ax.set_ylabel("Nombre d'essais")
    ax.set_title("Distribution des scores")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(labels, predictions, names, path):
    classes = list(names) + ([UNKNOWN] if UNKNOWN in set(labels) | set(predictions) else [])
    cm = confusion_matrix(labels, predictions, labels=classes)
    fig, ax = plt.subplots(figsize=(1.6 * len(classes) + 2, 1.6 * len(classes) + 1.5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vraie personne")
    ax.set_title("Identification")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Évalue le système : EER, seuil, identification et figures.")
    parser.add_argument("--unknown-speakers", type=int, default=10)
    parser.add_argument("--unknown-files", type=int, default=2)
    args = parser.parse_args()

    system = load_system(MODELS_DIR)
    if system["ubm"] is None or not system["speakers"]:
        raise SystemExit("Modèles manquants : lancez train_ubm puis enroll.")

    labels, names, scores = score_matrix(system)
    unknown = unknown_scores(system, names, args.unknown_speakers, args.unknown_files)
    genuine, impostor = split_trials(labels, names, scores, unknown)
    eer, threshold = compute_eer(genuine, impostor)

    closed = [names[i] for i in scores.argmax(axis=1)]
    closed_rate = np.mean([p == l for p, l in zip(closed, labels)])
    all_labels = labels + [UNKNOWN] * len(unknown)
    all_scores = np.vstack([scores, unknown]) if len(unknown) else scores
    open_pred = [names[r.argmax()] if r.max() >= threshold else UNKNOWN for r in all_scores]
    open_rate = np.mean([p == l for p, l in zip(open_pred, all_labels)])
    far, frr = far_frr(genuine, impostor, [threshold])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_det(genuine, impostor, FIGURES_DIR / "det.png")
    plot_scores(genuine, impostor, threshold, FIGURES_DIR / "scores.png")
    plot_confusion(all_labels, open_pred, names, FIGURES_DIR / "confusion.png")
    (MODELS_DIR / "threshold.json").write_text(json.dumps({"threshold": threshold, "eer": eer}, indent=2), encoding="utf-8")
    summary = {
        "threshold": threshold,
        "eer": eer,
        "far": float(far[0]),
        "frr": float(frr[0]),
        "closed_rate": float(closed_rate),
        "open_rate": float(open_rate),
        "n_home_tests": len(labels),
        "n_unknown_tests": int(len(unknown)),
        "ubm_components": int(system["ubm"].n_components),
        "people": names,
        "genuine": [round(float(v), 4) for v in genuine],
        "impostor": [round(float(v), 4) for v in impostor],
    }
    (MODELS_DIR / "evaluation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    n_comp = system["ubm"].n_components
    lines = [
        "Voice Lock - résultats de l'évaluation GMM-UBM",
        f"UBM : {n_comp} gaussiennes | personnes enrôlées : {', '.join(names)}",
        f"Fichiers de test : {len(labels)} (maison) + {len(unknown)} (LibriSpeech, locuteurs inconnus)",
        f"Essais clients : {len(genuine)} | essais imposteurs : {len(impostor)}",
        f"EER : {100 * eer:.2f} %",
        f"Seuil (point EER) : {threshold:.4f}",
        f"Au seuil : FAR = {100 * far[0]:.2f} %, FRR = {100 * frr[0]:.2f} %",
        f"Identification fermée (meilleur score) : {100 * closed_rate:.1f} % ({sum(p == l for p, l in zip(closed, labels))}/{len(labels)})",
        f"Identification ouverte (avec rejet 'inconnu') : {100 * open_rate:.1f} % ({sum(p == l for p, l in zip(open_pred, all_labels))}/{len(all_labels)})",
        f"Scores clients : min {genuine.min():.3f}, moyenne {genuine.mean():.3f}, max {genuine.max():.3f}",
        f"Scores imposteurs : min {impostor.min():.3f}, moyenne {impostor.mean():.3f}, max {impostor.max():.3f}",
    ]
    text = "\n".join(lines)
    (RESULTS_DIR / "resultats.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"Figures : {FIGURES_DIR} | seuil : {MODELS_DIR / 'threshold.json'}")


if __name__ == "__main__":
    main()
