"""Narration synced to animation.

    class Ep(VoiceScene):
        def construct(self):
            with self.narrate("A spectrum is a list of weights.") as vo:
                self.play(Create(plot), run_time=vo.left(0.6))   # 60% of the line's remaining audio
            # leaving the block waits out whatever audio is left

Each line is synthesised once by Kokoro-82M (see synth_server.py) and cached by
sha1(voice, speed, spoken text) under artifacts/explainer/audio, so re-renders only pay for edited lines.
`spoken=` overrides what is said while `text` stays what the subtitles show; PRONOUNCE applies
whole-word respellings to every line so acronyms read naturally.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import subprocess
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from manim import Scene, config

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
AUDIO_DIR = Path(os.environ.get("EXPLAINER_AUDIO", REPO / "artifacts/explainer/audio"))
TTS_PYTHON = os.environ.get(
    "EXPLAINER_TTS_PYTHON", str(Path.home() / ".local/share/uv/tools/tts/bin/python")
)
VOICE = os.environ.get("EXPLAINER_VOICE", "af_heart")
SPEED = float(os.environ.get("EXPLAINER_SPEED", "1.0"))

# Whole-token respellings applied to spoken text only. Kokoro's misaki G2P reads unknown
# capitals letter by letter, which is right for MRR but wrong for words like CASMI.
PRONOUNCE: dict[str, str] = {
    "m/z": "m over z",
    "MS/MS": "M S M S",
    "MS2": "M S 2",
    "MS1": "M S 1",
    "[M+H]+": "M plus H",
    "[M+Na]+": "M plus sodium",
    "[M-H]-": "M minus H",
    "DreaMS": "dreams",
    "FRIGID": "frigid",
    "MS-GPT": "M S G P T",
    "GeMS": "gems",
    "MassSpecGym": "mass spec gym",
    "InChIKey": "in-chee key",
    "InChIKeys": "in-chee keys",
    "InChI": "in-chee",
    "SMILES": "smiles",
    "QTOF": "Q-toff",
    "timsTOF": "tims-toff",
    "Orbitrap": "orbi-trap",
    "ICEBERG": "iceberg",
    "GLACIER": "glacier",
    "CFM-ID": "C F M I D",
    "MIST": "mist",
    "JESTR": "jester",
    "SIRIUS": "sirius",
    "CSI:FingerID": "C S I finger I D",
    "COCONUT": "coconut",
    "LOTUS": "lotus",
    "PubChem": "pub-chem",
    "NIST": "nist",
    "MCES": "M C E S",
    "SAFE": "safe",
    "eV": "electron volts",
    "ppm": "p p m",
    "Da": "daltons",
    "LightGBM": "light G B M",
    "LambdaRank": "lambda rank",
    "Enveda": "Envayda",
    "Fourier": "Foo-ree-ay",
    "Tanimoto": "tanny-moto",
    "MassIVE": "massive",
    "GeMS-A10": "gems A ten",
    "Graphormer": "graph-former",
    "BERT": "bert",
    "NIST20": "nist twenty",
    "ChemBERTa": "chem-berta",
    "NPLIB1": "N P lib one",
    "MACCS": "max",
    "DiffMS": "diff M S",
    "LoRA": "laura",
    "GPT-2": "G P T two",
}
_TOKEN = re.compile("|".join(re.escape(k) for k in sorted(PRONOUNCE, key=len, reverse=True)))


def respell(text: str) -> str:
    def sub(m: re.Match[str]) -> str:
        s, e = m.span()
        before = text[s - 1] if s else " "
        after = text[e] if e < len(text) else " "
        # only whole tokens: "MIST" in "MISTAKE" stays untouched
        if before.isalnum() or after.isalnum():
            return m.group(0)
        return PRONOUNCE[m.group(0)]

    return _TOKEN.sub(sub, text)


class _Synth:
    """One Kokoro process per manim process, started on the first cache miss."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()

    def _start(self) -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            [TTS_PYTHON, str(ROOT / "synth_server.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        ready = json.loads(proc.stdout.readline())
        assert ready.get("ready"), ready
        atexit.register(proc.terminate)
        return proc

    def __call__(self, spoken: str, out: Path) -> None:
        with self.lock:
            if self.proc is None:
                self.proc = self._start()
            tmp = out.with_suffix(f".{os.getpid()}.tmp.wav")
            req = {"text": spoken, "voice": VOICE, "speed": SPEED, "out": str(tmp)}
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Kokoro synth server exited; run synth_server.py by hand to see why")
            os.replace(tmp, out)  # atomic: parallel renders may race on a shared line


_synth = _Synth()


def wav_duration(path: Path) -> float:
    import wave

    with wave.open(str(path)) as f:
        return f.getnframes() / f.getframerate()


def said_text(text: str, spoken: str | None = None) -> str:
    return respell(spoken if spoken is not None else text)


def clip_for(text: str, spoken: str | None = None) -> tuple[Path, float]:
    said = said_text(text, spoken)
    key = hashlib.sha1(f"{VOICE}|{SPEED}|{said}".encode()).hexdigest()[:20]
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    path = AUDIO_DIR / f"{key}.wav"
    if not path.exists():
        _synth(said, path)
    return path, wav_duration(path)


@dataclass
class Line:
    scene: "VoiceScene"
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration

    def left(self, fraction: float = 1.0, floor: float = 0.3) -> float:
        """`fraction` of the audio still to play, as a run_time (never below `floor`)."""
        return max(floor, (self.end - self.scene.time) * fraction)


class VoiceScene(Scene):
    """Scene whose `narrate` blocks place audio and record subtitles."""

    def setup(self) -> None:
        super().setup()
        # (start, end, subtitle text, spoken text, clip path); qa_speech.py reads the last two
        self._subs: list[tuple[float, float, str, str, str]] = []

    @contextmanager
    def narrate(self, text: str, spoken: str | None = None, pad: float = 0.0):
        path, duration = clip_for(text, spoken)
        start = self.time
        self.add_sound(str(path))
        line = Line(self, start, duration)
        yield line
        rest = line.end + pad - self.time
        if rest > 1 / config.frame_rate:
            self.wait(rest)
        self._subs.append((start, start + duration, text, said_text(text, spoken), str(path)))

    def tear_down(self) -> None:
        super().tear_down()
        out = getattr(self.renderer.file_writer, "movie_file_path", None)
        if out and self._subs:
            Path(out).with_suffix(".subs.json").write_text(json.dumps(self._subs, indent=1))
