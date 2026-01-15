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

def time_stretch_ola(audio: np.ndarray, stretch: float, frame_size: int = 2048, hop_size: int = 512):
    """
    Time-stretch audio using simple overlap-add.
    stretch > 1.0  => longer
    stretch < 1.0  => shorter
    """
    num_samples, num_channels = audio.shape
    window = np.hanning(frame_size)

    output_length = int(num_samples * stretch)
    output = np.zeros((output_length, num_channels), dtype=np.float32)

    input_pos = 0.0
    output_pos = 0

    while int(input_pos) + frame_size < num_samples:
        frame = audio[int(input_pos):int(input_pos) + frame_size]
        frame = frame * window[:, None]

        end = output_pos + frame_size
        if end > output_length:
            break

        output[output_pos:end] += frame

        input_pos += hop_size / stretch
        output_pos += hop_size

    return output

def transpose_with_fixed_duration(audio: np.ndarray, semitones: float):
    ratio = semitones_to_ratio(semitones)

    # Step 1: pitch shift (changes duration)
    pitched = naive_transpose(audio, semitones)

    # Step 2: stretch back to original duration
    stretch = len(audio) / len(pitched)
    corrected = time_stretch_ola(pitched, stretch)

    return corrected

