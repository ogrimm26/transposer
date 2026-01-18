import numpy as np


# ============================================================
# Utilities
# ============================================================

def semitones_to_ratio(semitones: float) -> float:
    return 2 ** (semitones / 12.0)


def find_peaks(magnitude: np.ndarray):
    peaks = []
    for i in range(1, len(magnitude) - 1):
        if magnitude[i] > magnitude[i - 1] and magnitude[i] > magnitude[i + 1]:
            peaks.append(i)
    return np.array(peaks, dtype=int)


def spectral_flux(mag_prev: np.ndarray, mag_curr: np.ndarray):
    diff = mag_curr - mag_prev
    diff[diff < 0] = 0.0
    return np.sum(diff)


def resample_linear(audio: np.ndarray, target_length: int):
    src_len, num_channels = audio.shape
    src_pos = np.linspace(0, src_len - 1, target_length)

    left = np.floor(src_pos).astype(int)
    right = np.minimum(left + 1, src_len - 1)
    frac = src_pos - left

    out = np.zeros((target_length, num_channels), dtype=np.float32)
    for ch in range(num_channels):
        out[:, ch] = (
            (1.0 - frac) * audio[left, ch]
            + frac * audio[right, ch]
        )

    return out


# ============================================================
# Naive baselines (kept for comparison)
# ============================================================

def naive_transpose(audio: np.ndarray, semitones: float) -> np.ndarray:
    ratio = semitones_to_ratio(semitones)
    num_samples, _ = audio.shape

    indices = np.arange(0, num_samples, ratio)
    indices = indices[indices < num_samples].astype(int)

    return audio[indices, :]


def time_stretch_ola(
    audio: np.ndarray,
    stretch: float,
    frame_size: int = 2048,
    hop_size: int = 512,
):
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


# ============================================================
# STFT / ISTFT
# ============================================================

def stft(audio: np.ndarray, frame_size: int = 2048, hop_size: int = 512):
    num_samples, num_channels = audio.shape
    window = np.hanning(frame_size)

    pad = frame_size // 2
    padded = np.pad(audio, ((pad, pad), (0, 0)), mode="constant")

    frames = []
    for start in range(0, len(padded) - frame_size, hop_size):
        frame = padded[start:start + frame_size]
        frame = frame * window[:, None]
        spectrum = np.fft.rfft(frame, axis=0)
        frames.append(spectrum)

    return np.array(frames), pad


def istft(
    stft_data: np.ndarray,
    pad: int,
    frame_size: int = 2048,
    hop_size: int = 512,
):
    num_frames, _, num_channels = stft_data.shape
    window = np.hanning(frame_size)

    output_length = frame_size + hop_size * (num_frames - 1)
    output = np.zeros((output_length, num_channels), dtype=np.float32)
    window_sum = np.zeros(output_length, dtype=np.float32)

    for i, spectrum in enumerate(stft_data):
        frame = np.fft.irfft(spectrum, axis=0)
        frame = frame * window[:, None]

        start = i * hop_size
        end = start + frame_size

        output[start:end] += frame
        window_sum[start:end] += window

    nonzero = window_sum > 1e-6
    output[nonzero] /= window_sum[nonzero, None]

    return output[pad:-pad]


# ============================================================
# Phase Vocoder (time stretch + transient protection)
# ============================================================

def phase_vocoder_time_stretch(
    audio: np.ndarray,
    stretch: float,
    frame_size: int = 2048,
    hop_size: int = 512,
):
    stft_data, pad = stft(audio, frame_size, hop_size)
    num_frames, num_bins, num_channels = stft_data.shape

    omega = 2 * np.pi * np.arange(num_bins) / frame_size
    omega = omega[:, None]

    phase_acc = np.angle(stft_data[0])
    last_phase = np.angle(stft_data[0])

    output_frames = []

    time_step = 1.0 / stretch
    frame_index = 0.0

    TRANSIENT_THRESHOLD = 0.5 * np.mean(
        np.sum(np.abs(stft_data), axis=1)
    )

    while int(frame_index) < num_frames - 1:
        i = int(frame_index)

        mag = np.abs(stft_data[i])
        phase = np.angle(stft_data[i])

        if i > 0:
            prev_mag = np.abs(stft_data[i - 1])
            flux = spectral_flux(prev_mag, mag)
        else:
            flux = 0.0

        # ---- transient bypass ----
        if flux > TRANSIENT_THRESHOLD:
            output_frames.append(stft_data[i])
            phase_acc = phase
            last_phase = phase
            frame_index += time_step
            continue

        delta = phase - last_phase - omega * hop_size
        delta = np.mod(delta + np.pi, 2 * np.pi) - np.pi
        true_freq = omega + delta / hop_size

        # ---- identity phase locking ----
        for ch in range(num_channels):
            peaks = find_peaks(mag[:, ch])
            if len(peaks) == 0:
                continue

            for k in range(len(peaks)):
                start = peaks[k]
                end = peaks[k + 1] if k + 1 < len(peaks) else num_bins
                phase_acc[start:end, ch] = (
                    phase_acc[peaks[k], ch]
                    + (phase[start:end, ch] - phase[peaks[k], ch])
                )

        phase_acc += true_freq * hop_size * time_step
        output_frames.append(mag * np.exp(1j * phase_acc))

        last_phase = phase
        frame_index += time_step

    return istft(np.array(output_frames), pad, frame_size, hop_size)


# ============================================================
# Pitch shifting (final user-facing primitive)
# ============================================================

def phase_vocoder_pitch_shift(
    audio: np.ndarray,
    semitones: float,
    frame_size: int = 2048,
    hop_size: int = 512,
):
    ratio = semitones_to_ratio(semitones)

    stretched = phase_vocoder_time_stretch(
        audio,
        stretch=1.0 / ratio,
        frame_size=frame_size,
        hop_size=hop_size,
    )

    return resample_linear(stretched, audio.shape[0])
