import numpy as np


def semitones_to_ratio(semitones: float) -> float:
    return 2 ** (semitones / 12.0)


def naive_transpose(audio: np.ndarray, semitones: float) -> np.ndarray:
    """
    Naive pitch shift by resampling.
    This changes BOTH pitch and duration.
    audio shape: (samples, channels)
    """
    ratio = semitones_to_ratio(semitones)

    num_samples, num_channels = audio.shape

    indices = np.arange(0, num_samples, ratio)
    indices = indices[indices < num_samples].astype(int)

    return audio[indices, :]
