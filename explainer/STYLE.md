# Explainer series: how an episode is made

A 3Blue1Brown-style narrated series on the Enveda CASMI 2026 competition and the science behind it.
Animation is manim (Community v0.22, `explainer/.venv`). Narration is Kokoro-82M, a free Apache-2.0 TTS
running locally (`synth_server.py`), synced by `lib/voice.py`. `build.py` renders and stitches.

## Files

| path | what |
|---|---|
| `lib/voice.py` | `VoiceScene.narrate(text, spoken=None)`: audio + subtitles, synced; `PRONOUNCE` respellings |
| `lib/style.py` | palette (colour = meaning), `T` / `M` text, `heading`, `title_card`, `term_card`, `footnote`, `chip`, `boxed`, `flow_arrow` |
| `lib/mol.py` | `Molecule(smiles)`: skeletal formula from RDKit; `atoms[i]`, `bond(i, j)`, `fragment(ids)`, `cut_bonds(ids)`; `monoisotopic`, `PROTON`, `CAFFEINE` |
| `lib/spectrum.py` | `SpectrumPlot(mzs, ints)`: `grow()`, `peak(mz)`, `label_peak(mz)`, `morph_to(...)`, `mirror=True`; `load_msg(id)`, `cosine(a, b)`, `CAFFEINE_CE_SERIES` |
| `data/` | real spectra (see `data/README.md`) |
| `episodes/epNN_name.py` | one `VoiceScene` per episode |
| `episodes/smoke.py` | minimal working example of every helper |
| `../artifacts/explainer/factsheet.md` | sourced facts; numbers in narration come from here or from `docs/papers/*.md` |

## What makes it 3b1b and not a slide deck

- **Show, then name.** Build the picture first (a molecule breaking, peaks rising), then give it its word.
  A term gets a `term_card` the first time it matters and not before.
- **One idea per beat.** A narration line is one or two sentences, and the screen shows that idea.
  The voice, not on-screen text, carries the explanation; text on screen is labels, numbers and the
  occasional key phrase.
- **Continuity.** Objects persist and transform: the caffeine from one beat is moved, shrunk, or broken in the
  next, not faded out and redrawn. Use `Transform`, `ReplacementTransform`, `.animate`, `TransformFromCopy`,
  `LaggedStart`. Fade out what a section is done with, so the frame never accumulates clutter.
- **Colour is meaning, every episode:** spectra and peaks BLUE, molecules GREEN or element colours, the true answer
  GOLD, wrong answers and decoys RED, learned models PURPLE, databases and libraries TEAL, the thing to look at
  now YELLOW.
- **Curiosity first.** Open each episode on a question or a surprise. Pose the puzzle before the method. Ask
  the viewer what they would try, and then show why the naive idea fails.
- **Honest numbers.** Every figure must come from the fact sheet or a paper note, with its scope ("on
  MassSpecGym", "with the formula given"). When a published number was later shown to be inflated, saying so is
  part of the story. Do not state the retracted claims: the ".9 ceiling", ".30 of hidden weight is novel",
  or the placeholder test file's stats as facts about the hidden set.
- **Tone:** warm, precise and conversational, with "we" and "you". No hype words, no "revolutionary". Aim for
  about 150 spoken words a minute, and leave a beat of silence (`self.wait(0.5)`) after a reveal.

## Mechanics

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manim import *  # noqa: F403
from lib.style import *  # noqa: F403
from lib.mol import Molecule, CAFFEINE
from lib.spectrum import SpectrumPlot, load_msg, CAFFEINE_CE_SERIES
from lib.voice import VoiceScene

class Spectrometry(VoiceScene):
    def construct(self):
        with self.narrate("Caffeine weighs 194 daltons.") as vo:
            self.play(Create(caf.bonds), run_time=vo.left(0.5))   # half the line's remaining audio
            self.play(FadeIn(label), run_time=vo.left())           # the rest
        # leaving the block waits out the line
```

- **Timing.** `vo.left(f)` is the fraction f of the remaining audio, so animations stretch with the voice.
  Several plays can share one line. An animation that must be longer than its line simply runs on, and the next
  line starts after it.
- **Text.** LaTeX is not installed, so never use `Tex` / `MathTex`. Use `T(...)` (Fira Sans), `M(...)` (mono, for
  SMILES, m/z values and InChIKeys) or `MarkupText` for italics, sub- and superscripts (`C<sub>8</sub>H<sub>10</sub>`).
- **Spoken versus shown.** `narrate(text, spoken=...)` lets the subtitle read "MRR = .510" while the voice says
  "point five one oh". `PRONOUNCE` in `lib/voice.py` already respells m/z, CASMI, InChIKey, eV, ppm, QTOF and the
  model names. Add an entry there rather than misspelling a subtitle. Decimals like ".484" need `spoken=` ("point
  four eight four").
- **Frame.** The frame is 14.2 × 8 units with origin at the centre. Keep content inside ±6.6 × ±3.6, with headings
  at the top-left and footnotes at the bottom.
- **Length.** 4 to 7 minutes per episode. That is roughly 600 to 1,000 spoken words in 30 to 60 `narrate` lines.

## Rendering on this shared host

Renders are CPU jobs and must go through admission (AGENTS.md):

```bash
cd /home/marvin/Documents/repositories/casmi
scripts/host/cpujob --mem 3G --threads 2 --name explainer-ep02 -- \
  explainer/.venv/bin/python explainer/build.py render ep02 --quality l
```

Draft at `--quality l` (480p15); the lead renders the 1080p finals. Check the draft by looking at it. Grab frames
with `ffmpeg -ss T -i VIDEO -frames:v 1 /tmp/epNN_T.png` every few seconds, view them with the Read tool, then fix
any overlap, off-frame element, illegible label or empty stretch. Delete the PNGs afterwards (/tmp is RAM).
Narration clips are cached by text, so re-renders only synthesise edited lines.
