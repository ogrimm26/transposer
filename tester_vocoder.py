from transposer.io import load_audio, save_audio
from transposer.effects import phase_vocoder_pitch_shift


def test_pitch_shift(input_path: str, output_path: str, semitones: float):
    audio, sr = load_audio(input_path)
    shifted = phase_vocoder_pitch_shift(audio, semitones)
    save_audio(output_path, shifted, sr)
    print("Phase vocoder pitch shift complete")


if __name__ == "__main__":
    test_pitch_shift("song.wav", "pv_pitch.wav", semitones=5)
