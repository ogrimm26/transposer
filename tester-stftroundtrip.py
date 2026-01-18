from transposer.io import load_audio, save_audio
from transposer.effects import stft, istft
from transposer.effects import phase_vocoder_time_stretch


def test_stft_roundtrip(input_path: str, output_path: str):
    audio, sr = load_audio(input_path)
    spectrum, pad = stft(audio)
    reconstructed = istft(spectrum, pad)
    save_audio(output_path, reconstructed, sr)
    print("STFT round-trip complete")

def test_phase_vocoder(input_path: str, output_path: str, stretch: float):
    audio, sr = load_audio(input_path)
    stretched = phase_vocoder_time_stretch(audio, stretch)
    save_audio(output_path, stretched, sr)
    print("Phase vocoder stretch complete")


if __name__ == "__main__":
    test_phase_vocoder("song.wav", "pv_stretch.wav", stretch=1.5)