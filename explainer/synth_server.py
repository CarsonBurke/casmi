"""Kokoro-82M narration server.

Runs under the interpreter that has `kokoro` installed (the local `tts` tool env), so the manim
venv does not need torch. Protocol: one JSON request per stdin line,
{"text", "voice", "speed", "out"}; one JSON reply per stdout line, {"out", "duration"}.
The model loads once per manim process; cached clips never reach this server.
"""

import json
import os
import sys
import wave

import numpy as np
from kokoro import KPipeline

SR = 24_000
TAIL_S = 0.25  # breath of silence after each clip so consecutive lines don't collide


def write_wav(path: str, wav: np.ndarray) -> None:
    pcm = (np.clip(wav, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())


def main() -> None:
    # CPU by default: renders run as CPU jobs (--vram 0), and the 82M model is fast enough there.
    device = os.environ.get("EXPLAINER_TTS_DEVICE", "cpu")
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=device)
    print(json.dumps({"ready": True, "device": device}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        chunks = [
            np.asarray(audio, dtype=np.float32)
            for _, _, audio in pipe(req["text"], voice=req["voice"], speed=req["speed"])
            if audio is not None
        ]
        wav = np.concatenate(chunks + [np.zeros(int(TAIL_S * SR), np.float32)])
        write_wav(req["out"], wav)
        print(json.dumps({"out": req["out"], "duration": len(wav) / SR}), flush=True)


if __name__ == "__main__":
    main()
