"""Listen back to the narration: transcribe each rendered line with Whisper and flag lines whose
transcript strays from what was meant to be said (mispronounced terms, swallowed words, G2P misses).

    python qa_speech.py ep02 ep05 [--quality l] [--worst 15]

Reads the `.subs.json` sidecar that VoiceScene writes next to each render. Run it as a CPU job.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from math import gcd

from build import EPISODES, video_path

_WORD = re.compile(r"[a-z0-9]+")
_ONES = "zero one two three four five six seven eight nine".split()


def load_16k(path: str):
    """WAV -> float32 mono at Whisper's 16 kHz (manim pins a PyAV too old for faster-whisper's decoder)."""
    import wave

    import numpy as np
    from scipy.signal import resample_poly

    with wave.open(path) as f:
        sr = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    g = gcd(16_000, sr)
    return resample_poly(x, 16_000 // g, sr // g).astype(np.float32)


def norm(text: str) -> list[str]:
    words = _WORD.findall(text.lower().replace("-", " "))
    # single digits are spelled either way by TTS respellings and by Whisper; fold them
    return [_ONES[int(w)] if len(w) == 1 and w.isdigit() else w for w in words]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--quality", default="l")
    ap.add_argument("--worst", type=int, default=15)
    ap.add_argument("--model", default="small.en")
    a = ap.parse_args()

    from faster_whisper import WhisperModel

    model = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=2)
    for module, scene, _ in EPISODES:
        if a.names != ["all"] and not any(module.startswith(n) for n in a.names):
            continue
        subs = video_path(module, scene, a.quality).with_suffix(".subs.json")
        if not subs.exists():
            print(f"{module}: no render at {a.quality}")
            continue
        rows = []
        for _, _, shown, said, path in json.loads(subs.read_text()):
            segs, _ = model.transcribe(load_16k(path), language="en", beam_size=5)
            heard = " ".join(s.text for s in segs)
            ratio = difflib.SequenceMatcher(None, norm(said), norm(heard)).ratio()
            rows.append((ratio, shown, said, heard.strip()))
        mean = sum(r[0] for r in rows) / max(len(rows), 1)
        print(f"\n== {module}: {len(rows)} lines, mean word agreement {mean:.3f}")
        for ratio, shown, said, heard in sorted(rows)[: a.worst]:
            print(f"[{ratio:.2f}] said : {said}\n       heard: {heard}")


if __name__ == "__main__":
    main()
