import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from silence_trim import SAMPLE_RATE, detect_silences, main, read_wav_mono, tighten_audio, write_wav_mono


def make_tone(duration_sec: float, freq_hz: float = 440.0, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(round(duration_sec * SAMPLE_RATE)), dtype=np.float32) / SAMPLE_RATE
    return (np.sin(2.0 * np.pi * freq_hz * t) * amp).astype(np.float32)


def make_silence(duration_sec: float) -> np.ndarray:
    return np.zeros(int(round(duration_sec * SAMPLE_RATE)), dtype=np.float32)


class SilenceTrimTests(unittest.TestCase):
    def test_detect_and_tighten_frame_alignment(self) -> None:
        audio = np.concatenate([make_tone(1.0), make_silence(1.2), make_tone(0.83), make_silence(0.9), make_tone(0.5)])
        silences = detect_silences(audio, thresh_db=-36.0, min_dur_sec=0.30)
        self.assertEqual(len(silences), 2)

        out, report = tighten_audio(audio, fps=30, max_silence_sec=0.28)
        self.assertEqual(len(out) % (SAMPLE_RATE // 30), 0)
        self.assertEqual(report["output_samples"], len(out))
        self.assertEqual(report["cuts_count"], 2)
        self.assertLess(report["output_duration_sec"], report["input_duration_sec"] - 1.4)

    def test_cli_end_to_end_with_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in.wav"
            dst = root / "out.wav"
            rep = root / "report.json"

            audio = np.concatenate([make_tone(0.6), make_silence(1.0), make_tone(0.6)])
            write_wav_mono(src, audio)

            rc = main(["--input", str(src), "--output", str(dst), "--fps", "30", "--max-silence", "0.25", "--json", str(rep)])
            self.assertEqual(rc, 0)
            self.assertTrue(dst.is_file())
            self.assertTrue(rep.is_file())

            out_samples = read_wav_mono(dst)
            self.assertEqual(len(out_samples) % 1600, 0)

            data = json.loads(rep.read_text(encoding="utf-8"))
            self.assertEqual(data["cuts_count"], 1)
            self.assertAlmostEqual(data["output_duration_sec"], len(out_samples) / SAMPLE_RATE, places=2)

    def test_invalid_fps_raises(self) -> None:
        audio = make_tone(0.5)
        for bad_fps in (0, -30):
            with self.subTest(fps=bad_fps):
                with self.assertRaises(ValueError):
                    tighten_audio(audio, fps=bad_fps)

    def test_negative_max_silence_raises(self) -> None:
        audio = np.concatenate([make_tone(0.5), make_silence(0.6), make_tone(0.5)])
        with self.assertRaises(ValueError):
            tighten_audio(audio, max_silence_sec=-0.1)

    def test_zero_max_silence_report_math(self) -> None:
        audio = np.concatenate([make_tone(0.5), make_silence(0.6), make_tone(0.5)])
        _, report = tighten_audio(audio, fps=30, max_silence_sec=0.0)
        self.assertEqual(report["cuts_count"], 1)
        cut = report["cuts"][0]
        self.assertEqual(cut["kept_dur_sec"], 0.0)
        self.assertAlmostEqual(report["removed_duration_sec"], cut["original_dur_sec"], places=3)


if __name__ == "__main__":
    unittest.main()
