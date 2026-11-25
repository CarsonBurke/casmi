"""Render episodes and stitch them into one chaptered, subtitled film.

    python build.py render ep02 ep05 --quality l      # 480p15 drafts of two episodes
    python build.py render all                         # 1080p30 finals
    python build.py stitch                             # -> artifacts/explainer/casmi_explained.mp4 (+ .srt)

Run renders as CPU jobs on the shared host, e.g.
    scripts/host/cpujob --mem 3G --threads 2 --name explainer-ep02 -- explainer/.venv/bin/python explainer/build.py render ep02
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "artifacts/explainer"
MEDIA = OUT / "media/videos"

# (module, scene class, chapter title) in viewing order
EPISODES = [
    ("ep01_puzzle", "Puzzle", "1. The puzzle: one molecule, twenty-five guesses"),
    ("ep02_spectrometry", "Spectrometry", "2. How a mass spectrometer weighs a molecule"),
    ("ep03_notation", "Notation", "3. Writing molecules down"),
    ("ep04_models", "Models", "4. Two directions: inverse and forward models"),
    ("ep05_dreams", "Dreams", "5. DreaMS: learning from 700 million unlabeled spectra"),
    ("ep06_denovo", "Denovo", "6. Writing molecules no database has: FRIGID and MS-GPT"),
    ("ep07_together", "Together", "7. Putting it together, and how to fool yourself"),
]
QUALITY = {"l": ("854,480", 15, "480p15"), "m": ("1280,720", 30, "720p30"), "h": ("1920,1080", 30, "1080p30")}


def video_path(module: str, scene: str, q: str) -> Path:
    return MEDIA / module / QUALITY[q][2] / f"{scene}.mp4"


def render(names: list[str], q: str) -> None:
    res, fps, _ = QUALITY[q]
    chosen = EPISODES if names == ["all"] else [e for e in EPISODES if any(e[0].startswith(n) for n in names)]
    if not chosen:
        sys.exit(f"no episode matches {names}")
    for module, scene, _ in chosen:
        # A private text (SVG) cache per episode: renders running in parallel race on a shared one.
        cfg = OUT / "cfg" / f"{module}.cfg"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(
            (ROOT / "manim.cfg").read_text().replace("../artifacts/explainer/media", str(OUT / "media"))
            + f"text_dir = {OUT / 'media' / 'texts' / module}\n"
        )
        cmd = [sys.executable, "-m", "manim", "render", "-c", str(cfg), "-r", res, "--fps", str(fps),
               f"episodes/{module}.py", scene]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout)


def _srt_time(t: float) -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def stitch(q: str) -> None:
    parts = [(video_path(m, s, q), title) for m, s, title in EPISODES]
    missing = [str(p) for p, _ in parts if not p.exists()]
    if missing:
        sys.exit("render these first:\n  " + "\n  ".join(missing))

    concat = OUT / "concat.txt"
    # Manim's audio track ends with the last narration line, a little before the video. Concatenating
    # as-is would slide every later episode's voice earlier than its pictures, so pad each episode's
    # audio with silence to its own video length first (video is stream-copied, so this is cheap).
    padded_dir = OUT / "padded"
    padded_dir.mkdir(exist_ok=True)
    padded = []
    for path, _ in parts:
        out = padded_dir / f"{path.parent.parent.name}.mp4"
        if not out.exists() or out.stat().st_mtime < path.stat().st_mtime:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-map", "0:v", "-map", "0:a",
                 "-c:v", "copy", "-af", "apad", "-shortest", "-c:a", "aac", "-b:a", "192k", str(out)],
                check=True,
            )
        padded.append(out)
    concat.write_text("".join(f"file '{p}'\n" for p in padded))
    meta = [";FFMETADATA1", "title=CASMI explained"]
    srt, offset, n = [], 0.0, 0
    for path, title in parts:
        dur = _probe_duration(path)
        meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={round(offset * 1000)}",
                 f"END={round((offset + dur) * 1000)}", f"title={title}"]
        subs = path.with_suffix(".subs.json")
        for start, end, text, *_ in json.loads(subs.read_text()) if subs.exists() else []:
            n += 1
            srt.append(f"{n}\n{_srt_time(offset + start)} --> {_srt_time(offset + end)}\n{text}\n")
        offset += dur
    (OUT / "chapters.txt").write_text("\n".join(meta) + "\n")
    srt_path = OUT / "casmi_explained.srt"
    srt_path.write_text("\n".join(srt))

    final = OUT / "casmi_explained.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-i", str(OUT / "chapters.txt"), "-i", str(srt_path),
         "-map", "0:v", "-map", "0:a", "-map", "2:s", "-map_metadata", "1", "-map_chapters", "1",
         "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
         "-metadata:s:s:0", "language=eng", "-movflags", "+faststart", str(final)],
        check=True,
    )
    print(f"{final}  ({offset / 60:.1f} min, {len(parts)} chapters, {n} subtitle lines)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("names", nargs="+", help="episode prefixes like ep02, or 'all'")
    r.add_argument("--quality", choices=QUALITY, default="h")
    s = sub.add_parser("stitch")
    s.add_argument("--quality", choices=QUALITY, default="h")
    a = ap.parse_args()
    render(a.names, a.quality) if a.cmd == "render" else stitch(a.quality)


if __name__ == "__main__":
    main()
