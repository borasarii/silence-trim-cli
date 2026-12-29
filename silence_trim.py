#!/usr/bin/env python3
"""Tighten long pauses in speech recordings and lock output to exact video frame boundaries."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48000


def detect_silences(
    samples: np.ndarray,
    thresh_db: float = -36.0,
    min_dur_sec: float = 0.30,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[int, int]]:
    """Return (start_sample, end_sample) ranges whose 10 ms RMS stays below thresh_db."""
    win = int(sample_rate * 0.01)
    n_win = len(samples) // win
    if n_win == 0:
        return []
    rms = np.sqrt(np.mean(samples[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-12)
    silent = 20.0 * np.log10(rms) < thresh_db

    ranges: list[tuple[int, int]] = []
    in_sil = False
    start = 0
    for i, flag in enumerate(silent):
        if flag and not in_sil:
            in_sil = True
            start = i
        elif not flag and in_sil:
            in_sil = False
            if (i - start) * 0.01 >= min_dur_sec:
                ranges.append((start * win, i * win))
    if in_sil and (n_win - start) * 0.01 >= min_dur_sec:
        ranges.append((start * win, len(samples)))
    return ranges


def tighten_audio(
    samples: np.ndarray,
    *,
    fps: int = 30,
    max_silence_sec: float = 0.28,
    min_detect_sec: float = 0.30,
    thresh_db: float = -36.0,
    fade_ms: float = 8.0,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, dict]:
    """Shorten pauses longer than max_silence_sec and pad output to an exact frame boundary."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if max_silence_sec < 0:
        raise ValueError(f"max_silence_sec must be non-negative, got {max_silence_sec}")
    if sample_rate % fps != 0:
        raise ValueError(f"sample_rate ({sample_rate}) must be divisible by fps ({fps})")
    spf = sample_rate // fps
    silences = detect_silences(samples, thresh_db=thresh_db, min_dur_sec=min_detect_sec, sample_rate=sample_rate)

    fade_len = max(1, int(sample_rate * fade_ms / 1000.0))
    fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    chunks: list[np.ndarray] = []
    cuts: list[dict] = []
    cursor = 0
    removed_samples = 0

    for sil_s, sil_e in silences:
        if sil_s > cursor:
            seg = samples[cursor:sil_s].copy()
            if len(seg) > 2 * fade_len:
                seg[:fade_len] *= fade_in
                seg[-fade_len:] *= fade_out
            chunks.append(seg)
        orig_len = sil_e - sil_s
        keep_len = max(0, min(orig_len, int(round(max_silence_sec * sample_rate))))
        if keep_len > 0:
            chunks.append(np.zeros(keep_len, dtype=np.float32))
        if orig_len > keep_len:
            removed_samples += orig_len - keep_len
            cuts.append({
                "start_sec": round(sil_s / sample_rate, 3),
                "end_sec": round(sil_e / sample_rate, 3),
                "original_dur_sec": round(orig_len / sample_rate, 3),
                "kept_dur_sec": round(keep_len / sample_rate, 3),
            })
        cursor = sil_e

    if cursor < len(samples):
        seg = samples[cursor:].copy()
        if len(seg) > 2 * fade_len:
            seg[:fade_len] *= fade_in
            seg[-fade_len:] *= fade_out
        chunks.append(seg)

    out = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    rem = len(out) % spf
    pad_samples = (spf - rem) if rem else 0
    if pad_samples:
        out = np.pad(out, (0, pad_samples))

    report = {
        "sample_rate": sample_rate,
        "fps": fps,
        "samples_per_frame": spf,
        "input_duration_sec": round(len(samples) / sample_rate, 3),
        "output_duration_sec": round(len(out) / sample_rate, 3),
        "output_samples": len(out),
        "output_frames": len(out) // spf,
        "removed_duration_sec": round(removed_samples / sample_rate, 3),
        "padded_samples": pad_samples,
        "cuts_count": len(cuts),
        "cuts": cuts,
    }
    return out, report


def read_wav_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1 and w.getsampwidth() == 2:
            raw = w.readframes(w.getnframes())
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    raise ValueError("Input WAV must be 48 kHz mono 16-bit PCM")


def load_audio(path: Path, ffmpeg: str = "ffmpeg") -> np.ndarray:
    """Load 48 kHz mono PCM WAV directly, or transcode other audio formats via FFmpeg."""
    if path.suffix.lower() == ".wav":
        try:
            return read_wav_mono(path)
        except ValueError:
            pass
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(path), "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(tmp_path)],
            check=True,
        )
        return read_wav_mono(tmp_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def write_wav_mono(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", "-i", type=Path, required=True, help="Input audio file (WAV/MP3/M4A)")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output 48 kHz mono PCM WAV")
    p.add_argument("--fps", type=int, default=30, help="Target video frame rate (default: 30)")
    p.add_argument("--max-silence", type=float, default=0.28, help="Max silence duration to keep in seconds")
    p.add_argument("--min-detect", type=float, default=0.30, help="Min silence duration to detect in seconds")
    p.add_argument("--thresh-db", type=float, default=-36.0, help="Silence threshold in dBFS (default: -36)")
    p.add_argument("--json", type=Path, default=None, help="Optional path to write JSON cut report")
    p.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg binary path (default: ffmpeg)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"Input file not found: {args.input}")
    samples = load_audio(args.input, ffmpeg=args.ffmpeg)
    trimmed, report = tighten_audio(
        samples,
        fps=args.fps,
        max_silence_sec=args.max_silence,
        min_detect_sec=args.min_detect,
        thresh_db=args.thresh_db,
    )
    write_wav_mono(args.output, trimmed)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Done: {report['input_duration_sec']:.3f}s -> {report['output_duration_sec']:.3f}s "
        f"({report['output_frames']} frames @ {report['fps']}fps, {report['cuts_count']} cuts)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
