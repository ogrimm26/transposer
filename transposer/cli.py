import argparse
from transposer.io import load_audio, save_audio
from transposer.effects import naive_transpose
from transposer.effects import naive_transpose, transpose_with_fixed_duration

def main():
    parser = argparse.ArgumentParser(prog="transposer")
    parser.add_argument("input", help="Input WAV file")
    parser.add_argument("output", help="Output WAV file")
    parser.add_argument(
        "--transpose",
        type=float,
        default=0.0,
        help="Transpose in semitones (positive or negative)",
    )

    args = parser.parse_args()

    audio, sr = load_audio(args.input)

    if args.transpose != 0.0:
        audio = transpose_with_fixed_duration(audio, args.transpose)

    save_audio(args.output, audio, sr)

    print(f"Done. Transpose = {args.transpose} semitones")


if __name__ == "__main__":
    main()
