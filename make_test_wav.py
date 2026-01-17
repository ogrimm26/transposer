import numpy as np
import soundfile as sf

sr = 44100
t = np.linspace(0, 1, sr, endpoint=False)
tone = 0.2 * np.sin(2 * np.pi * 440 * t)

audio = np.column_stack([tone, tone])  # stereo
sf.write("test.wav", audio, sr)
