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
import numpy as np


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


def istft(stft_data: np.ndarray, pad: int, frame_size: int = 2048, hop_size: int = 512):
    num_frames, freq_bins, num_channels = stft_data.shape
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

    # Remove padding
    return output[pad:-pad]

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

    while int(frame_index) < num_frames - 1:
        i = int(frame_index)

        mag = np.abs(stft_data[i])
        phase = np.angle(stft_data[i])

        delta = phase - last_phase - omega * hop_size
        delta = np.mod(delta + np.pi, 2 * np.pi) - np.pi
        true_freq = omega + delta / hop_size

        # ---- PHASE LOCKING ----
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

    output_stft = np.array(output_frames)
    return istft(output_stft, pad, frame_size, hop_size)

def phase_vocoder_pitch_shift(
    audio: np.ndarray,
    semitones: float,
    frame_size: int = 2048,
    hop_size: int = 512,
):
    """
    Pitch shift using phase vocoder.
    Preserves duration.
    """
    ratio = semitones_to_ratio(semitones)

    # Step 1: time-stretch by inverse ratio
    stretched = phase_vocoder_time_stretch(
        audio,
        stretch=1.0 / ratio,
        frame_size=frame_size,
        hop_size=hop_size,
    )

    # Step 2: resample back to original length
    num_samples = audio.shape[0]
    indices = np.linspace(0, len(stretched) - 1, num_samples).astype(int)

    return stretched[indices, :]

def find_peaks(magnitude: np.ndarray):
    """
    Simple peak picker.
    Returns indices of local maxima.
    """
    peaks = []
    for i in range(1, len(magnitude) - 1):
        if magnitude[i] > magnitude[i - 1] and magnitude[i] > magnitude[i + 1]:
            peaks.append(i)
    return np.array(peaks, dtype=int)


