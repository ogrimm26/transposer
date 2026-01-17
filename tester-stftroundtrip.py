from transposer.io import load_audio, save_audio
from transposer.effects import stft, istft


def test_stft_roundtrip(input_path: str, output_path: str):
    audio, sr = load_audio(input_path)
    spectrum, pad = stft(audio)
    reconstructed = istft(spectrum, pad)
    save_audio(output_path, reconstructed, sr)
    print("STFT round-trip complete")


if __name__ == "__main__":
    test_stft_roundtrip("song.wav", "stft_roundtrip.wav")
