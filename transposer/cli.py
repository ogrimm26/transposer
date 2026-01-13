import argparse
from transposer.io import load_audio, save_audio

def main():
    parser = argparse.ArgumentParser(prog="transposer")
    parser.add_argument("input", help="Input WAV file")
    parser.add_argument("output", help="Output WAV file")

    args = parser.parse_args()

    audio, sr = load_audio(args.input)
    save_audio(args.output, audio, sr)

    print(f"Loaded and saved audio at {sr} Hz")


if __name__ == "__main__":
    main()
