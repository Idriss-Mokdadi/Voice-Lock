import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from src.config import FIGURES_DIR, FMAX, FMIN, FRAME_LENGTH, HOP_LENGTH, N_FFT, N_MELS, SR
from src.features import load_audio, mfcc, preemphasis
from src.vad import energy_threshold, frame_energy_db, frame_signal, frame_zcr, speech_segments

STFT_ARGS = dict(n_fft=N_FFT, win_length=FRAME_LENGTH, hop_length=HOP_LENGTH, window="hamming", center=False)


def frame_times(n_frames):
    return (np.arange(n_frames) * HOP_LENGTH + FRAME_LENGTH / 2) / SR


def panel_signal(ax, y):
    t = np.arange(len(y)) / SR
    ax.plot(t, y, lw=0.5, color="tab:blue")
    for i, (start, end) in enumerate(speech_segments(y)):
        ax.axvspan(start, end, color="tab:green", alpha=0.2, label="Parole (VAD)" if i == 0 else None)
    ax.set_xlim(0, t[-1])
    ax.set_ylabel("Amplitude")
    ax.set_title("Signal et zones de parole détectées")
    ax.legend(loc="upper right")


def panel_energy(ax, y):
    frames = frame_signal(y)
    energy = frame_energy_db(frames)
    t = frame_times(len(energy))
    ax.plot(t, energy, color="tab:orange", label="Énergie (dB)")
    ax.axhline(energy_threshold(energy), color="k", ls="--", lw=1, label="Seuil d'énergie")
    ax.set_ylabel("Énergie (dB)")
    ax.set_xlim(0, len(y) / SR)
    twin = ax.twinx()
    twin.plot(t, frame_zcr(frames), color="tab:purple", lw=0.8, alpha=0.7, label="ZCR")
    twin.set_ylabel("ZCR")
    lines = ax.get_legend_handles_labels()
    lines2 = twin.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper right")
    ax.set_title("Énergie et taux de passages par zéro par trame (25 ms)")


def panel_stft(ax, cax, y):
    S = librosa.amplitude_to_db(np.abs(librosa.stft(preemphasis(y), **STFT_ARGS)), ref=np.max)
    img = librosa.display.specshow(S, sr=SR, hop_length=HOP_LENGTH, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
    plt.colorbar(img, cax=cax, format="%+.0f dB")
    ax.set_title("Spectrogramme (STFT, fenêtre de Hamming 25 ms, pas 10 ms)")


def panel_mel(ax, cax, y):
    M = librosa.feature.melspectrogram(y=preemphasis(y), sr=SR, n_mels=N_MELS, fmin=FMIN, fmax=FMAX, **STFT_ARGS)
    img = librosa.display.specshow(librosa.power_to_db(M, ref=np.max), sr=SR, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", fmin=FMIN, fmax=FMAX, ax=ax, cmap="magma")
    plt.colorbar(img, cax=cax, format="%+.0f dB")
    ax.set_title(f"Spectrogramme Mel ({N_MELS} filtres)")


def panel_mfcc(ax, cax, y):
    C = mfcc(preemphasis(y))
    C = (C - C.mean(axis=1, keepdims=True)) / np.maximum(C.std(axis=1, keepdims=True), 1e-8)
    img = librosa.display.specshow(C, sr=SR, hop_length=HOP_LENGTH, x_axis="time", ax=ax, cmap="coolwarm", vmin=-3, vmax=3)
    plt.colorbar(img, cax=cax)
    ax.set_ylabel("Coefficient")
    ax.set_yticks(np.arange(C.shape[0]) + 0.5, [str(i) for i in range(C.shape[0])])
    ax.set_title(f"MFCC ({C.shape[0]} coefficients, normalisés par coefficient)")


def panel_filterbank(ax):
    bank = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    freqs = np.linspace(0, SR / 2, bank.shape[1])
    for f in bank:
        ax.plot(freqs, f / f.max(), lw=1)
    ax.set_xlim(0, SR / 2)
    ax.set_xlabel("Fréquence (Hz)")
    ax.set_ylabel("Gain normalisé")
    ax.set_title(f"Banc de {N_MELS} filtres triangulaires Mel")


PANELS = [
    ("signal_vad", panel_signal, False),
    ("energie_zcr", panel_energy, False),
    ("stft", panel_stft, True),
    ("mel", panel_mel, True),
    ("mfcc", panel_mfcc, True),
]


def draw(panel, ax, cax, y, needs_cbar):
    if needs_cbar:
        panel(ax, cax, y)
    else:
        cax.axis("off")
        panel(ax, y)


def panel_figure(n_rows, height):
    fig, grid = plt.subplots(n_rows, 2, figsize=(11, height * n_rows), gridspec_kw={"width_ratios": [40, 1], "wspace": 0.12}, squeeze=False)
    for ax in grid[1:, 0]:
        ax.sharex(grid[0, 0])
    return fig, grid


def make_figures(path, out_dir=FIGURES_DIR):
    path = Path(path)
    y = load_audio(path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{path.parent.name}_{path.stem}"
    written = []

    fig, grid = panel_figure(len(PANELS), 3)
    for (ax, cax), (_, panel, needs_cbar) in zip(grid, PANELS):
        draw(panel, ax, cax, y, needs_cbar)
        ax.set_xlabel("")
    grid[-1, 0].set_xlabel("Temps (s)")
    grid[0, 0].set_xlim(0, len(y) / SR)
    fig.suptitle(f"Chaîne de traitement : {path.parent.name}/{path.name}", fontsize=14)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.95, bottom=0.04, hspace=0.35)
    combined = out_dir / f"{prefix}_chaine.png"
    fig.savefig(combined, dpi=200)
    plt.close(fig)
    written.append(combined)

    for name, panel, needs_cbar in PANELS:
        fig, grid = panel_figure(1, 3.5)
        ax, cax = grid[0]
        draw(panel, ax, cax, y, needs_cbar)
        ax.set_xlabel("Temps (s)")
        ax.set_xlim(0, len(y) / SR)
        fig.subplots_adjust(left=0.08, right=0.92, top=0.9, bottom=0.15)
        out = out_dir / f"{prefix}_{name}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        written.append(out)

    fig, ax = plt.subplots(figsize=(10, 3.5))
    panel_filterbank(ax)
    fig.tight_layout()
    out = out_dir / "filtres_mel.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    written.append(out)
    return written


def main():
    parser = argparse.ArgumentParser(description="Trace les figures de la chaîne de traitement pour un fichier audio.")
    parser.add_argument("path")
    args = parser.parse_args()
    for out in make_figures(args.path):
        print(f"Enregistré : {out}")


if __name__ == "__main__":
    main()
