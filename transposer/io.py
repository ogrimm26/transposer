import soundfile as sf
import numpy as np

def load_audio(path: str):
    """
    Returns:
        audio: np.ndarray of shape (samples, channels)
        sr: sample rate (int)
    """
    audio, sr = sf.read(path, always_2d=True)
    audio = audio.astype(np.float32)
    return audio, sr

def save_audio(path: str, audio: np.ndarray, sr: int):
    sf.write(path, audio, sr)