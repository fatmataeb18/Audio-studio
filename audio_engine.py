"""Audio processing functions, ported from the Colab notebook.

Everything here works on float32 arrays shaped (channels, samples).
No web code lives in this file, so it can be tested or reused on its own.
Functions raise ValueError for bad parameters; main.py turns that into HTTP 400.
"""
from __future__ import annotations

import numpy as np
import librosa

CHORD_ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
CHORD_SHAPES = {"major": (0, 4, 7), "minor": (0, 3, 7)}


# ---------------------------------------------------------------- helpers
def duration(y: np.ndarray, sr: int) -> float:
    return y.shape[-1] / sr


def to_mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=0) if y.ndim == 2 else y


def match_channels(y: np.ndarray, target: int) -> np.ndarray:
    """Make y have `target` channels (mono is duplicated, extra channels are averaged)."""
    if y.shape[0] == target:
        return y
    if target == 1:
        return y.mean(axis=0, keepdims=True)
    mono = y.mean(axis=0, keepdims=True)
    return np.repeat(mono, target, axis=0)


def resample(y: np.ndarray, orig_sr: float, target_sr: float) -> np.ndarray:
    if orig_sr == target_sr:
        return y
    return np.stack([librosa.resample(c, orig_sr=orig_sr, target_sr=target_sr) for c in y]).astype(np.float32)


def pad_to(y: np.ndarray, length: int) -> np.ndarray:
    extra = length - y.shape[-1]
    return y[..., :length] if extra <= 0 else np.pad(y, ((0, 0), (0, extra)))


def peak_of(y: np.ndarray) -> float:
    return float(np.max(np.abs(y))) if y.size else 0.0


# ---------------------------------------------------------------- levels
def change_volume(y: np.ndarray, gain: float) -> np.ndarray:
    if gain < 0:
        raise ValueError("gain must be zero or greater.")
    return np.clip(y * gain, -1.0, 1.0).astype(np.float32)


def normalize_peak(y: np.ndarray, target_db: float) -> np.ndarray:
    peak = peak_of(y)
    if peak < 1e-8:
        return y
    target = 10 ** (target_db / 20.0)
    return np.clip(y * (target / peak), -1.0, 1.0).astype(np.float32)


def fade(y: np.ndarray, sr: int, fade_in: float, fade_out: float) -> np.ndarray:
    if fade_in < 0 or fade_out < 0:
        raise ValueError("Fade times cannot be negative.")
    n = y.shape[-1]
    out = y.copy()
    n_in = min(int(fade_in * sr), n)
    n_out = min(int(fade_out * sr), n)
    if n_in > 0:
        out[..., :n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)
    if n_out > 0:
        out[..., n - n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)
    return out


# ---------------------------------------------------------------- time
def trim(y: np.ndarray, sr: int, start: float, end: float | None) -> np.ndarray:
    total = y.shape[-1]
    a = max(0, int(start * sr))
    b = total if end is None else min(total, int(end * sr))
    if a >= b:
        raise ValueError("Trim start must be before trim end (and inside the audio).")
    return y[..., a:b]


def reverse(y: np.ndarray) -> np.ndarray:
    return y[..., ::-1].copy()


def change_speed(y: np.ndarray, sr: int, factor: float, keep_pitch: bool) -> np.ndarray:
    if not 0.25 <= factor <= 4.0:
        raise ValueError("Speed must be between 0.25x and 4x.")
    if keep_pitch:
        # Option B in the notebook: time-stretch, pitch stays about the same.
        return np.stack([librosa.effects.time_stretch(c, rate=factor) for c in y]).astype(np.float32)
    # Option A: speed and pitch change together (like a tape).
    return np.stack([librosa.resample(c, orig_sr=sr * factor, target_sr=sr) for c in y]).astype(np.float32)


# ---------------------------------------------------------------- combine
def merge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate((a, match_channels(b, a.shape[0])), axis=-1)


def mix(a: np.ndarray, b: np.ndarray, vol_a: float, vol_b: float) -> np.ndarray:
    b = match_channels(b, a.shape[0])
    length = max(a.shape[-1], b.shape[-1])
    out = pad_to(a, length) * float(np.clip(vol_a, 0, 2)) + pad_to(b, length) * float(np.clip(vol_b, 0, 2))
    peak = peak_of(out)
    return (out / peak if peak > 1.0 else out).astype(np.float32)


def chord_frequencies(name: str) -> list[float]:
    try:
        root, quality = name.split("-")
        midi = 60 + CHORD_ROOTS[root]
        return [440.0 * 2 ** ((midi + s - 69) / 12) for s in CHORD_SHAPES[quality]]
    except (ValueError, KeyError):
        raise ValueError(f"Unknown chord '{name}'. Use something like C-major or A-minor.")


def add_background_chord(y: np.ndarray, sr: int, name: str, level: float) -> np.ndarray:
    """Synthesize a soft chord, fade it in/out, and mix it under the audio."""
    if not 0.0 <= level <= 1.0:
        raise ValueError("Chord level must be between 0 and 1.")
    n = y.shape[-1]
    t = np.arange(n) / sr
    tone = sum(np.sin(2 * np.pi * f * t) for f in chord_frequencies(name)) / 3.0
    ramp = min(int(2 * sr), n // 2)
    env = np.ones(n)
    if ramp > 0:
        env[:ramp] = np.linspace(0, 1, ramp)
        env[n - ramp:] = np.linspace(1, 0, ramp)
    music = np.repeat((0.8 * tone * env)[np.newaxis, :], y.shape[0], axis=0)
    return np.clip(y * (1.0 - level) + music * level, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- cleaning
def noise_reduce(y: np.ndarray, sr: int, strength: float) -> np.ndarray:
    import noisereduce as nr  # imported here so the server still starts without it
    s = float(np.clip(strength, 0.0, 1.0))
    return np.stack([nr.reduce_noise(y=c, sr=sr, prop_decrease=s) for c in y]).astype(np.float32)


def spectral_filter(y: np.ndarray, sr: int) -> np.ndarray:
    """Experimental: median nearest-neighbour filtering of the magnitude spectrum.
    Each channel is processed separately so stereo stays stereo."""
    out = []
    for c in y:
        stft = librosa.stft(c)
        mag, phase = librosa.magphase(stft)
        cleaned = librosa.decompose.nn_filter(mag, aggregate=np.median, metric="cosine", width=2)
        out.append(librosa.istft(cleaned * phase, length=len(c)))
    return np.stack(out).astype(np.float32)


# ---------------------------------------------------------------- analysis
def analyze(y: np.ndarray, sr: int) -> dict:
    mono = to_mono(y)
    rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
    peak = peak_of(y)
    centroid = librosa.feature.spectral_centroid(y=mono, sr=sr)[0]
    points = 120
    if len(centroid) > points:
        centroid = np.array([c.mean() for c in np.array_split(centroid, points)])
    db = lambda v: round(20 * float(np.log10(max(v, 1e-9))), 1)
    return {
        "duration": round(duration(y, sr), 3),
        "sample_rate": int(sr),
        "channels": int(y.shape[0]),
        "peak_db": db(peak),
        "rms_db": db(rms),
        "clipping": bool(peak >= 0.999),
        "centroid_mean": round(float(np.mean(centroid)), 1),
        "centroid_curve": [round(float(c), 1) for c in centroid],
    }
