import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, label, median_filter

from src.config import FRAME_LENGTH, HOP_LENGTH, SR

EPS = 1e-10
ENERGY_RATIO = 0.35
MIN_RANGE_DB = 6.0
MIN_DYNAMIC_DB = 10.0
ABS_FLOOR_DB = -55.0
UNVOICED_MARGIN_DB = 6.0
ZCR_THRESHOLD = 0.25
MEDIAN_FRAMES = 5
GAP_FRAMES = 15
HANGOVER_FRAMES = 8
MIN_SEGMENT_FRAMES = 10
MIN_SPEECH_DURATION = 0.3


def frame_signal(y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH):
    y = np.asarray(y, dtype=np.float32).ravel()
    if y.size <= frame_length:
        n_frames = 1
    else:
        n_frames = 1 + int(np.ceil((y.size - frame_length) / hop_length))
    total = (n_frames - 1) * hop_length + frame_length
    padded = np.pad(y, (0, total - y.size))
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return padded[idx]


def frame_energy_db(frames):
    return 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS)


def frame_zcr(frames):
    signs = np.signbit(frames)
    return np.mean(signs[:, 1:] != signs[:, :-1], axis=1)


def energy_threshold(energy_db):
    noise = np.percentile(energy_db, 10)
    peak = np.percentile(energy_db, 99)
    span = max(peak - noise, MIN_RANGE_DB)
    return max(noise + ENERGY_RATIO * span, ABS_FLOOR_DB)


def remove_short_segments(mask, min_frames=MIN_SEGMENT_FRAMES):
    labels, n = label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_frames
    keep[0] = False
    return keep[labels]


def speech_mask(y):
    frames = frame_signal(y)
    energy = frame_energy_db(frames)
    zcr = frame_zcr(frames)
    if np.percentile(energy, 99) - np.percentile(energy, 10) < MIN_DYNAMIC_DB:
        return np.zeros(energy.size, dtype=bool)
    threshold = energy_threshold(energy)
    voiced = energy > threshold
    unvoiced = (energy > threshold - UNVOICED_MARGIN_DB) & (zcr > ZCR_THRESHOLD)
    mask = voiced | unvoiced
    if mask.size >= MEDIAN_FRAMES:
        mask = median_filter(mask.astype(np.uint8), size=MEDIAN_FRAMES, mode="nearest").astype(bool)
    if mask.any():
        mask = binary_closing(mask, structure=np.ones(GAP_FRAMES), border_value=0) | mask
        mask = remove_short_segments(mask)
    if mask.any():
        mask = binary_dilation(mask, structure=np.ones(2 * HANGOVER_FRAMES + 1))
    return mask


def frames_to_samples(mask, n_samples):
    keep = np.zeros(n_samples, dtype=bool)
    for i in np.flatnonzero(mask):
        start = i * HOP_LENGTH
        keep[start:start + FRAME_LENGTH] = True
    return keep


def speech_segments(y, sr=SR):
    mask = speech_mask(y)
    keep = frames_to_samples(mask, len(y))
    edges = np.diff(np.concatenate(([0], keep.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(s / sr, e / sr) for s, e in zip(starts, ends)]


def apply_vad(y, sr=SR, min_speech=MIN_SPEECH_DURATION):
    y = np.asarray(y, dtype=np.float32).ravel()
    if y.size == 0 or np.max(np.abs(y)) < 1e-4:
        return np.zeros(0, dtype=np.float32)
    keep = frames_to_samples(speech_mask(y), y.size)
    speech = y[keep]
    if speech.size < min_speech * sr:
        return np.zeros(0, dtype=np.float32)
    return speech


def speech_ratio(y):
    mask = speech_mask(y)
    return float(mask.mean()) if mask.size else 0.0
