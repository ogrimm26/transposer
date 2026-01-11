import argparse

def main():
    parser = argparse.ArgumentParser(prog="transposer")
    parser.add_argument("input", help="Input WAV file")
    parser.add_argument("output", help="Output WAV file")

    args = parser.parse_args()

    print(f"Input file: {args.input}")
    print(f"Output file: {args.output}")

if __name__ == "__main__":
    main()
