# silence-trim-cli

Command-line tool that tightens long pauses in speech recordings and pads the output to an exact video frame boundary (`48 kHz` mono 16-bit PCM WAV).

Built for programmatic video pipelines where audio drift is unacceptable: at **48 kHz / 30 fps**, every frame is exactly **1,600 samples**.

## Features

- RMS-based silence detection with configurable dBFS threshold and minimum duration
- Short `8 ms` edge fades on cut boundaries to prevent clicks
- Exact sample-level padding to `sample_rate / fps` multiples
- Optional JSON cut report (`--json`) with removed timestamps and output frame count
- Supports WAV directly and other formats (MP3, M4A, etc.) via FFmpeg

## Requirements

- Python **3.10+**
- `numpy>=1.24`
- FFmpeg on `PATH` (only required for non-WAV inputs or resampling)

## Usage

```bash
pip install -r requirements.txt
python silence_trim.py -i raw.wav -o master.wav --fps 30 --max-silence 0.28 --json cuts.json
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
